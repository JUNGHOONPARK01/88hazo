#!/usr/bin/env python3
"""Run the 100-frame condition and export measurement results.

All input preparation and package installation must finish before this command.
Each case starts a new run_all.py process and an empty, unique result directory.
The common photo-based 2D result is computed once within this experiment session.
Reconstruction and height-dependent recommendation are calculated for every case.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
import zipfile

from benchmark_report import build_comparison

HELPER_ROOT = Path(__file__).resolve().parent
APP_ROOT = Path(__file__).resolve().parents[2]


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean_json(value), ensure_ascii=False,
                                    indent=2, allow_nan=False), encoding='utf-8')


def read_json(path, errors):
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(value, dict):
            raise ValueError('JSON root must be an object')
        return value
    except (OSError, ValueError) as exc:
        errors.append(f'{path.name}: {exc}')
        return {}


def parser():
    ap = argparse.ArgumentParser(description='영상 프레임 100장 단일 조건 실행 및 결과 저장')
    for name in ('left', 'right', 'top'):
        ap.add_argument('--' + name, type=Path, nargs=2, required=True)
    ap.add_argument('--video', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=APP_ROOT / 'benchmark_results')
    ap.add_argument('--frames', nargs='+', type=int, default=[100],
                    help='이 패키지는 100장으로 고정됩니다. 이전 코랩의 프레임 목록도 100장으로 변환합니다.')
    ap.add_argument('--sfm-device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--matching', choices=['sequential', 'exhaustive'], default='sequential')
    ap.add_argument('--sequential-overlap', type=int, default=10)
    ap.add_argument('--dense-max-size', type=int, default=800)
    ap.add_argument('--mvs-max-frames', type=int, default=40)
    ap.add_argument('--mvs-source-count', type=int, default=6)
    ap.add_argument('--patchmatch-iterations', type=int, default=3)
    ap.add_argument('--patchmatch-window-step', type=int, default=2)
    ap.add_argument('--colmap-python', default=sys.executable)
    ap.add_argument('--length-mode', choices=['both', 'pca', 'a4'], default='both')
    ap.add_argument('--scale-mode', choices=['length', 'axis'], default='length')
    ap.add_argument('--no-outline-cleanup', action='store_true')
    ap.add_argument('--height-scale', choices=['none', 'mean'], default='mean')
    ap.add_argument('--foot-side', choices=['left', 'right'])
    ap.add_argument('--weights', type=Path)
    ap.add_argument('--no-arch', action='store_true')
    ap.add_argument('--sock', choices=['thin', 'normal', 'thick'], default='normal')
    ap.add_argument('--situation', choices=['all', 'daily', 'running', 'training', 'outdoor', 'classic'], default='all')
    ap.add_argument('--fps', type=float, default=5.0)
    ap.add_argument('--no-show', action='store_true', help='비교 실행은 항상 파일 저장 모드로 동작')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--checkpoint-dir', type=Path,
                    help='조건 완료마다 경량 ZIP과 비교표를 복사할 폴더 (예: 마운트한 Google Drive)')
    return ap


def validate_args(args, app_dir):
    if args.repeats < 1:
        raise ValueError('--repeats must be >= 1')
    if not args.frames or any(n < 3 for n in args.frames):
        raise ValueError('--frames must contain integers >= 3')
    if len(set(args.frames)) != len(args.frames):
        raise ValueError('--frames contains duplicate conditions')
    if not math.isfinite(args.fps) or args.fps <= 0:
        raise ValueError('--fps must be positive and finite')
    for name in ('sequential_overlap', 'dense_max_size', 'patchmatch_iterations', 'patchmatch_window_step', 'mvs_source_count'):
        if getattr(args, name) < 1:
            raise ValueError('--' + name.replace('_', '-') + ' must be >= 1')
    if args.mvs_max_frames < 3:
        raise ValueError('--mvs-max-frames must be >= 3')
    for group in ('left', 'right', 'top'):
        values = getattr(args, group)
        if len(values) != 2:
            raise ValueError(f'--{group} requires exactly 2 photos')
        setattr(args, group, [p.expanduser().resolve() for p in values])
    args.video = args.video.expanduser().resolve()
    paths = [args.video, *args.left, *args.right, *args.top]
    if args.weights is not None:
        args.weights = args.weights.expanduser().resolve()
        paths.append(args.weights)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ValueError('입력 파일이 없습니다: ' + ', '.join(missing))
    if not (app_dir / 'run_all.py').is_file():
        raise ValueError(f'run_all.py not found in {app_dir}')
    args.output = args.output.expanduser().resolve()
    if args.checkpoint_dir is not None:
        args.checkpoint_dir = args.checkpoint_dir.expanduser().resolve()


def make_command(args, app_dir, case_dir, frame_count, reuse_2d=None, only_2d=False):
    command = [sys.executable, str(app_dir / 'run_all.py'), '--no-show',
               '--output', str(case_dir / 'results'),
               '--left', *map(str, args.left), '--right', *map(str, args.right),
               '--top', *map(str, args.top), '--video', str(args.video),
               '--fps', str(args.fps), '--max-frames', str(frame_count),
               '--sfm-device', args.sfm_device, '--colmap-python', str(args.colmap_python),
               '--matching', args.matching, '--sequential-overlap', str(args.sequential_overlap),
               '--dense-max-size', str(args.dense_max_size), '--mvs-max-frames', str(args.mvs_max_frames),
               '--mvs-source-count', str(args.mvs_source_count),
               '--patchmatch-iterations', str(args.patchmatch_iterations),
               '--patchmatch-window-step', str(args.patchmatch_window_step),
               '--length-mode', args.length_mode, '--scale-mode', args.scale_mode,
               '--height-scale', args.height_scale,
               '--sock', args.sock, '--situation', args.situation]
    if args.foot_side:
        command.extend(['--foot-side', args.foot_side])
    if args.weights:
        command.extend(['--weights', str(args.weights)])
    if args.no_arch:
        command.append('--no-arch')
    if args.no_outline_cleanup:
        command.append('--no-outline-cleanup')
    if reuse_2d:
        command.extend(['--reuse-2d', str(reuse_2d)])
    if only_2d:
        command.append('--only-2d')
    return command


def collect_case(record, only_2d=False):
    errors = record['errors']
    case_dir = Path(record['output_dir'])
    summaries = sorted((case_dir / 'results').glob('*/summary.json'),
                       key=lambda p: (p.stat().st_mtime_ns, str(p)))
    if not summaries and only_2d:
        summaries = sorted((case_dir / 'results').glob('*/2d_summary.json'),
                           key=lambda p: (p.stat().st_mtime_ns, str(p)))
    if not summaries:
        record['run_dir'] = None
        for key in ('summary', 'metrics', 'video_metrics', 'frames', 'registration', 'mvs', 'recommendations'):
            record[key] = {}
        errors.append('summary.json이 생성되지 않았습니다. run_log.txt를 확인하세요.')
        return
    if len(summaries) > 1:
        errors.append(f'결과 폴더 {len(summaries)}개 발견: 마지막 결과만 비교합니다.')
    run_dir = summaries[-1].parent
    record['run_dir'] = str(run_dir)
    record['summary'] = read_json(summaries[-1], errors)
    record['metrics'] = read_json(run_dir / 'metrics.json', errors)
    record['video_metrics'] = read_json(run_dir / '0_video' / 'metrics.json', errors)
    record['frames'] = read_json(run_dir / '0_video' / 'frames.json', errors)
    record['registration'] = read_json(run_dir / '0_video' / 'registration.json', errors)
    record['mvs'] = read_json(run_dir / '0_video' / 'mvs_selection.json', errors)
    record['recommendations'] = {
        mode: read_json(run_dir / f'4_recommend_{mode}' / 'recommendation.json', errors)
        for mode in record['summary'].get('length_modes', ['pca', 'a4'])
    }


def detailed_report(record, app_dir):
    """Keep rendering time separate from pipeline wall time."""
    module_path = app_dir / 'a4_detect' / '_pipeline' / 'benchmark_legacy_report.py'
    if not record.get('run_dir') or not module_path.is_file():
        record['report_wall_seconds'] = None
        record['report_status'] = 'unavailable'
        return
    started = time.perf_counter()
    try:
        spec = importlib.util.spec_from_file_location('benchmark_legacy_report', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.build_report(Path(record['run_dir']), app_dir,
                            Path(record['output_dir']) / 'run_log.txt',
                            record['pipeline_wall_seconds'])
        record['report_status'] = 'ok'
    except Exception as exc:
        record['report_status'] = 'failed'
        record['errors'].append(f'상세 보고서 생성 실패: {type(exc).__name__}: {exc}')
        (Path(record['output_dir']) / 'report_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    finally:
        record['report_wall_seconds'] = time.perf_counter() - started


def stop_process(proc):
    """Stop the pipeline and its COLMAP child when a benchmark is interrupted."""
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        return proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name != 'nt':
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        return proc.wait()


def run_case(args, app_dir, case_dir, frame_count, repeat, reuse_2d=None,
             shared_2d_wall_seconds=None, only_2d=False):
    case_dir.mkdir(parents=True, exist_ok=False)
    record = {'condition_id': case_dir.name, 'repeat': repeat,
              'requested_frames': frame_count, 'sfm_device': args.sfm_device,
              'output_dir': str(case_dir), 'run_dir': None,
              'returncode': None, 'pipeline_wall_seconds': None,
              'report_wall_seconds': None, 'errors': [], 'cancelled': False,
              'length_modes': ['pca', 'a4'] if args.length_mode == 'both' else [args.length_mode],
              'matching': args.matching, 'dense_max_size': args.dense_max_size,
              'scale_mode': args.scale_mode, 'outline_cleanup_enabled': not args.no_outline_cleanup,
              'mvs_max_frames': args.mvs_max_frames,
              'shared_2d_reused': bool(reuse_2d), 'shared_2d_summary_path': str(reuse_2d) if reuse_2d else None,
              'shared_2d_wall_seconds': shared_2d_wall_seconds,
              'two_d_strategy': 'shared_session' if reuse_2d else ('shared_preparation' if only_2d else 'fallback_independent')}
    command = make_command(args, app_dir, case_dir, frame_count, reuse_2d, only_2d)
    record['command'] = command
    env = dict(os.environ, MPLBACKEND='Agg', QT_QPA_PLATFORM='offscreen',
               PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    proc = None
    started = time.perf_counter()
    with (case_dir / 'run_log.txt').open('w', encoding='utf-8', buffering=1) as log:
        try:
            proc = subprocess.Popen(command, cwd=app_dir, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding='utf-8', errors='replace', bufsize=1,
                                    start_new_session=(os.name != 'nt'))
            for line in proc.stdout:
                log.write(line)
                stripped = line.strip()
                if stripped.startswith(('====', '→', '[SfM', '[MVS', '[BENCH', 'Traceback', '경고')):
                    print(line.rstrip(), flush=True)
            record['returncode'] = proc.wait()
        except KeyboardInterrupt:
            record['cancelled'] = True
            record['errors'].append('사용자가 실행을 중단했습니다.')
            if proc is not None:
                record['returncode'] = stop_process(proc)
        except Exception as exc:
            record['errors'].append(f'{type(exc).__name__}: {exc}')
            log.write(traceback.format_exc())
            if proc is not None and proc.poll() is None:
                record['returncode'] = stop_process(proc)
        finally:
            record['pipeline_wall_seconds'] = time.perf_counter() - started
            if proc is not None and proc.stdout is not None:
                proc.stdout.close()
    collect_case(record, only_2d=only_2d)
    if not only_2d:
        detailed_report(record, app_dir)
    record['estimated_standalone_pipeline_seconds'] = (
        record['pipeline_wall_seconds'] + shared_2d_wall_seconds
        if reuse_2d and shared_2d_wall_seconds is not None else None)
    write_json(case_dir / 'case_record.json', record)
    return record


def lightweight_member(path, root):
    """Keep measurements, diagnostics, final foot clouds and logs, not MVS caches."""
    rel = path.relative_to(root)
    if path.suffix.lower() == '.zip' or 'dense' in rel.parts or 'frames' in rel.parts:
        return False
    if len(rel.parts) == 1:
        return path.suffix.lower() in {'.json', '.csv', '.html', '.txt'} and path.name not in {'delivery_metrics.json', 'archive_timing.json'}
    if path.name in {'run_log.txt', 'report_error.txt', 'case_record.json'}:
        return True
    if path.name in {'summary.json', '2d_summary.json', 'metrics.json', 'report.html'}:
        return True
    if '0_video' in rel.parts:
        return path.name in {'frames.json', 'registration.json', 'mvs_selection.json'}
    if any(part == '1_2d' or part.startswith(('2_3d_', '4_recommend_')) for part in rel.parts):
        if path.suffix.lower() in {'.json', '.csv', '.png', '.jpg', '.jpeg', '.html'}:
            return True
        return path.name in {'foot_candidate_mm.ply', 'foot_candidate_outline_mm.ply',
                             'foot_calibrated_to_2d_mm.ply'}
    return False


def make_archive(root):
    archive = root / 'benchmark_results.zip'
    temporary = root / '.benchmark_results.partial.zip'
    started = time.perf_counter()
    count = 0
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and lightweight_member(p, root):
                z.write(p, p.relative_to(root).as_posix())
                count += 1
    payload_seconds = time.perf_counter() - started
    payload_receipt = {'payload_compression_wall_seconds': payload_seconds,
                       'archive_size_bytes_before_timing_receipt': temporary.stat().st_size,
                       'payload_members': count,
                       'note': '결과 본문을 압축하는 데 걸린 실측시간입니다. 이 시간 영수증을 ZIP에 추가하는 시간은 제외합니다. ZIP 전체 완료시간·최종 크기는 외부 delivery_metrics.json에 저장됩니다.'}
    write_json(root / 'archive_timing.json', payload_receipt)
    with zipfile.ZipFile(temporary, 'a', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        z.write(root / 'archive_timing.json', 'archive_timing.json')
    temporary.replace(archive)
    receipt = {'archive': str(archive), 'archive_wall_seconds': time.perf_counter() - started,
               'payload_compression_wall_seconds': payload_seconds,
               'archive_size_bytes': archive.stat().st_size,
               'archive_members': count + 1,
               'note': 'archive_wall_seconds는 시간 영수증 추가까지 포함한 ZIP 전체 생성시간입니다. 본문 압축시간은 ZIP 내부 archive_timing.json에서도 확인할 수 있습니다. 원본 DB/깊이맵/프레임 폴더는 실험 폴더에 남아 있습니다.'}
    write_json(root / 'delivery_metrics.json', receipt)
    return receipt


def save_checkpoint(root, checkpoint_dir, completed, requested, final=False, archive=None):
    """Copy only finished artifacts; failure is reported without aborting later cases.

    A checkpoint is a readable partial result, not a resume cache. It deliberately
    excludes the large frame/database/depth-map trees and contains no input data.
    """
    if checkpoint_dir is None:
        return None
    started = time.perf_counter()
    target = Path(checkpoint_dir) / root.name
    event = {'completed_conditions': completed, 'requested_conditions': requested,
             'final': final, 'destination': str(target), 'status': 'pending',
             'created_utc': datetime.now(timezone.utc).isoformat()}
    try:
        if target.resolve().is_relative_to(root.resolve()):
            raise ValueError('checkpoint-dir must be outside this experiment directory')
        write_json(root / 'checkpoint_status.json', dict(event, status='prepared',
                   note='완료한 조건의 결과 스냅샷입니다. 전송 결과는 checkpoint_events.json에 기록합니다. SfM/MVS 중간캐시를 통한 계산 재개 파일은 포함하지 않습니다.'))
        receipt = archive if archive is not None else make_archive(root)
        target.mkdir(parents=True, exist_ok=True)
        names = ('comparison.html', 'comparison.csv', 'comparison.json', 'stage_times.csv',
                 'benchmark_records.json', 'benchmark_manifest.json', 'shared_2d_record.json',
                 'session_metrics.json', 'checkpoint_status.json', 'checkpoint_events.json', 'delivery_metrics.json')
        paths = [root / name for name in names if (root / name).is_file()]
        paths.append(Path(receipt['archive']))
        # Each file replaces its previous completed copy only after transfer finishes.
        for source in paths:
            temporary = target / ('.' + source.name + '.partial')
            shutil.copy2(source, temporary)
            temporary.replace(target / source.name)
        event['status'] = 'ok'
        print(f'[CHECKPOINT] {completed}/{requested} 조건 결과 저장: {target}', flush=True)
    except Exception as exc:
        event['status'] = 'failed'
        event['error'] = f'{type(exc).__name__}: {exc}'
        print(f'[CHECKPOINT WARNING] 중간 백업 실패: {event["error"]}. 실험은 계속합니다.', flush=True)
    event['wall_seconds'] = time.perf_counter() - started
    return event


def write_checkpoint_events(root, events):
    """Write the completed transfer receipt separately to avoid cyclic ZIP timings."""
    path = root / 'checkpoint_events.json'
    write_json(path, events)
    if not events or events[-1]['status'] != 'ok':
        return
    target = Path(events[-1]['destination']) / path.name
    try:
        temporary = target.with_name('.' + target.name + '.partial')
        shutil.copy2(path, temporary)
        temporary.replace(target)
    except OSError as exc:
        print(f'[CHECKPOINT WARNING] 백업 영수증 복사 실패: {exc}', flush=True)


def run_benchmark(args, app_dir=None):
    app_dir = (Path(app_dir) if app_dir is not None else APP_ROOT).resolve()
    validate_args(args, app_dir)
    # Older Colab notebooks explicitly pass --frames 100 60 40.
    # Normalize before writing settings or launching any condition.
    if args.frames != [100]:
        print(f'[FRAMES] 전달된 프레임 조건 {args.frames} → 100장만 실행합니다.', flush=True)
    args.frames = [100]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root = args.output / ('frame_benchmark_' + stamp)
    root.mkdir(parents=True, exist_ok=False)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'settings': vars(args), 'app_dir': str(app_dir),
                'process_python': sys.executable, 'python_version': sys.version,
                'source_sha256': {p.relative_to(app_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(app_dir.rglob('*.py')) if '__pycache__' not in p.parts},
                'input_files': [{'path': str(p), 'size_bytes': p.stat().st_size,
                                 'mtime_ns': p.stat().st_mtime_ns}
                                for p in [args.video, *args.left, *args.right, *args.top]],
                'timing_definition': '조건별 pipeline_wall_seconds: 설치·업로드·입력검사 및 공통 2D 완료 후 subprocess 시작 직전부터 종료까지. 공통 2D 시간과 상세 보고서/비교표/ZIP 시간은 별도. estimated_standalone_pipeline_seconds는 공통 2D와 조건 시간을 더한 추정치이며 독립 전체실행 실측이 아닙니다. SfM/MVS 캐시는 공유하지 않지만 OS/GPU 캐시 효과를 제거한 cold benchmark를 뜻하지 않습니다.',
                'comparison_note': '영상 프레임 100장 단일 조건을 실행합니다. 60·40장 조건은 실행하지 않습니다. 기존 결과 형식을 유지하므로 정상 결과의 자기 자신 대비 속도비는 1, 치수 차이는 0입니다. 실측 정확도를 뜻하지 않습니다.'}
    write_json(root / 'benchmark_manifest.json', manifest)
    records = []
    export_times = []
    checkpoint_events = []
    suite_started = time.perf_counter()
    print('[BENCHMARK] 공통 사진 2D 측정 1회 실행', flush=True)
    shared = run_case(args, app_dir, root / 'shared_2d', args.frames[0], 0, only_2d=True)
    shared_candidates = sorted((root / 'shared_2d' / 'results').glob('*/2d_summary.json'))
    if not shared_candidates:
        shared_candidates = sorted((root / 'shared_2d' / 'results').glob('*/summary.json'))
    reuse_2d = None
    for path in reversed(shared_candidates):
        candidate = read_json(path, shared['errors'])
        if candidate and (path.name == '2d_summary.json' or '2d' in candidate):
            reuse_2d = path
            break
    if reuse_2d is None:
        shared['errors'].append('공통 2D 결과를 저장하지 못해 각 프레임 조건에서 2D를 개별 계산합니다.')
        print('[BENCHMARK] 공통 2D 저장 실패: 각 조건에서 2D 개별 실행으로 전환', flush=True)
    shared['reusable_summary_path'] = str(reuse_2d) if reuse_2d else None
    write_json(root / 'shared_2d_record.json', shared)
    cancelled = shared['cancelled']
    for repeat in range(1, args.repeats + 1):
        if cancelled:
            break
        for frame_count in args.frames:
            case_id = f'repeat_{repeat:02d}_{args.sfm_device}_{frame_count:03d}_frames'
            print(f'\n[BENCHMARK] 반복 {repeat}/{args.repeats} · 프레임 {frame_count}장 · {args.sfm_device}', flush=True)
            record = run_case(args, app_dir, root / case_id, frame_count, repeat,
                              reuse_2d=reuse_2d, shared_2d_wall_seconds=shared['pipeline_wall_seconds'])
            records.append(record)
            write_json(root / 'benchmark_records.json', records)
            export_started = time.perf_counter()
            build_comparison(root, records)
            export_times.append(time.perf_counter() - export_started)
            print(f"[BENCHMARK] {case_id}: {record['summary'].get('status', 'NO_SUMMARY')} · {record['pipeline_wall_seconds']:.1f}초", flush=True)
            event = save_checkpoint(root, args.checkpoint_dir, len(records), len(args.frames) * args.repeats)
            if event is not None:
                checkpoint_events.append(event)
                write_checkpoint_events(root, checkpoint_events)
            if record['cancelled']:
                cancelled = True
                break
        if cancelled:
            break
    complete = len(records) == len(args.frames) * args.repeats and not cancelled
    if not records:
        build_comparison(root, records)
    all_ok = complete and all(r['returncode'] == 0 and r['summary'].get('status') == 'OK'
                             and r['frames'].get('saved_frames') == r['requested_frames'] for r in records)
    write_json(root / 'session_metrics.json', {
        'suite_complete': complete, 'all_conditions_ok': all_ok, 'cancelled': cancelled,
        'shared_2d_wall_seconds': shared['pipeline_wall_seconds'],
        'shared_2d_returncode': shared['returncode'], 'shared_2d_reused': bool(reuse_2d),
        'completed_conditions': len(records), 'requested_conditions': len(args.frames) * args.repeats,
        'suite_wall_seconds_before_archive': time.perf_counter() - suite_started,
        'comparison_export_wall_seconds': export_times,
        'comparison_export_total_wall_seconds': sum(export_times),
        'checkpoint_events': checkpoint_events,
        'checkpoint_total_wall_seconds_before_final_archive': sum(e['wall_seconds'] for e in checkpoint_events),
        'archive_timing_location': 'archive_timing.json (ZIP 내부: 본문 압축시간), delivery_metrics.json (ZIP 외부: 영수증 추가 포함 전체시간)',
        'timing_note': 'suite 시간은 조건별 계산·상세 보고서·중간 비교표·중간 백업 저장을 포함합니다. 조건별 pipeline 시간은 백업을 제외합니다. 단계 시간은 부모/자식이 중첩될 수 있으므로 모두 더하지 마세요.'})
    if args.checkpoint_dir is not None:
        write_json(root / 'checkpoint_status.json', {
            'completed_conditions': len(records), 'requested_conditions': len(args.frames) * args.repeats,
            'final': True, 'status': 'prepared',
            'note': '이번 세션의 최종 결과 스냅샷입니다. 전송 결과는 외부 checkpoint_events.json에 기록합니다.'})
    receipt = make_archive(root)
    event = save_checkpoint(root, args.checkpoint_dir, len(records), len(args.frames) * args.repeats,
                            final=True, archive=receipt)
    if event is not None:
        checkpoint_events.append(event)
        write_checkpoint_events(root, checkpoint_events)
    print(f'\n비교 보고서: {root / "comparison.html"}\n결과 ZIP: {receipt["archive"]}', flush=True)
    return {'root': str(root), 'records': records, 'archive': receipt, 'complete': complete,
            'all_ok': all_ok, 'cancelled': cancelled, 'checkpoint_events': checkpoint_events}


def main(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    try:
        result = run_benchmark(args)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    # Partial/failed results are still exported. Exit 2 makes this visible to scripts.
    return 0 if result['all_ok'] else (130 if result['cancelled'] else 2)


if __name__ == '__main__':
    sys.exit(main())
