#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""영상 -> 초당 4장 프레임 추출 -> COLMAP(pycolmap) SfM + MVS -> dense 폴더

출력 폴더는 auto_foot_a4.py 가 받는 COLMAP dense/0 과 같은 구조입니다.
  <out>/frames/            추출한 프레임 (frame_00000.jpg ...)
  <out>/dense/fused.ply    밀집 점군
  <out>/dense/images/      왜곡 보정 사진
  <out>/dense/sparse/      왜곡 보정 카메라 (PINHOLE)

사용
  python video_to_dense.py VIDEO OUT_DIR --fps 5 --max-frames 100
  python video_to_dense.py colmap model_converter --input_path A --output_path B --output_type TXT
    (COLMAP 실행 파일이 없을 때 auto_foot_a4.py 의 `colmap model_converter` 호출을 대신함)

필요: opencv, CUDA 지원 pycolmap (예: pycolmap-cuda12), NVIDIA GPU.
실험 기본값: 순차 매칭 overlap=10, dense 긴 변=800, MVS 최대=40장,
PatchMatch 반복=3, window_step=2. source 최대6장 및 geometric consistency 유지.
SIFT 장치는 기존 수정본과 같은 CUDA이며 실패하면 CPU로 재시도합니다. --sfm-device cpu 로 고정할 수 있습니다.
기존 v4와 비교해 속도/품질이 달라질 수 있는 실험 설정입니다.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import sqlite3
from contextlib import closing
from pathlib import Path

HELPER_ROOT = Path(__file__).resolve().parent / 'a4_detect' / '_pipeline'
if str(HELPER_ROOT) not in sys.path:
    sys.path.insert(0, str(HELPER_ROOT))
from benchmark_metrics import Meter

MAX_IMAGE_SIZE = 1600      # 프레임 저장/특징 추출 최대 변 (v4 와 동일)
MAX_FEATURES = 8192        # SIFT 특징 수 (v4 와 동일)
DENSE_IMAGE_SIZE = 800
MAX_FRAMES = 100
SOURCE_IMAGES = 6
MVS_MAX_FRAMES = 40
PATCHMATCH_ITERATIONS = 3
PATCHMATCH_WINDOW_STEP = 2


def select_frames(candidates, max_frames):
    """Keep sharp representatives across time; fill empty bins without duplicates.

    Input candidates have already passed the original blur filter. With enough
    candidates, return exactly max_frames; otherwise return every valid frame.
    This is temporal coverage, not an anatomical/view-direction classifier.
    """
    if max_frames < 3:
        raise ValueError('max_frames must be >= 3')
    ordered = sorted(candidates, key=lambda c: (c['time_seconds'], c['frame_index']))
    if len(ordered) <= max_frames:
        return ordered
    start, end = ordered[0]['time_seconds'], ordered[-1]['time_seconds']
    bins = [[] for _ in range(max_frames)]
    for candidate in ordered:
        k = min(max_frames - 1, int((candidate['time_seconds'] - start) /
                                    max(end - start, 1e-9) * max_frames))
        bins[k].append(candidate)
    selected = [max(group, key=lambda c: (c['sharpness'], -c['frame_index']))
                for group in bins if group]
    names = {c['file'] for c in selected}
    remaining = [c for c in ordered if c['file'] not in names]
    while len(selected) < max_frames:
        # Fill the widest temporal gaps first; sharpness and index break ties.
        choice = max(remaining, key=lambda c: (
            min(abs(c['time_seconds'] - s['time_seconds']) for s in selected),
            c['sharpness'], -c['frame_index']))
        selected.append(choice)
        names.add(choice['file'])
        remaining.remove(choice)
    return [c for c in ordered if c['file'] in names]


def extract_frames(video, out_dir, fps=4.0, max_size=MAX_IMAGE_SIZE, max_frames=MAX_FRAMES):
    """영상 시간 기준으로 1/fps 초마다 후보를 추출하고 흐림 프레임을 제거."""
    import cv2
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('영상을 열 수 없습니다. MP4(H.264)로 변환해서 다시 넣어주세요.')
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(video_fps) or video_fps <= 0:
        cap.release()
        raise ValueError('영상의 프레임레이트를 읽을 수 없습니다.')
    if not 0 < fps <= video_fps:
        cap.release()
        raise ValueError("추출 FPS는 0보다 크고 영상 FPS 이하여야 합니다.")
    import statistics
    interval, next_t, index, saved = 1.0 / fps, 0.0, 0, []
    candidates = []
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    while True:
        ok, image = cap.read()
        if not ok:
            break
        t = index / video_fps
        if t + 1e-6 >= next_t:
            h, w = image.shape[:2]
            scale = min(1.0, max_size / max(h, w))
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            path = out_dir / f'frame_{len(candidates):05d}.jpg'
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            factor = min(1.0, 800 / max(gray.shape))
            if factor < 1:
                gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                cap.release()
                raise OSError(f'프레임 저장 실패: {path}')
            candidates.append({'file': path.name, 'frame_index': index, 'time_seconds': round(t, 3), 'sharpness': round(score, 3)})
            next_t += interval
        index += 1
    cap.release()
    median = statistics.median([c['sharpness'] for c in candidates]) if candidates else 0.0
    rejected = []
    for i, c in enumerate(candidates):
        local = statistics.median([x['sharpness'] for x in candidates[max(0, i-4):i+5]])
        threshold = max(15.0, .25 * median, .45 * local)
        if c['sharpness'] < threshold:
            (out_dir / c['file']).unlink()
            rejected.append({**c, 'threshold': round(threshold, 3), 'reason': 'low_sharpness'})
        else:
            saved.append(c)
    valid_count = len(saved)
    keep = {c['file'] for c in select_frames(saved, max_frames)}
    limited = [c for c in saved if c['file'] not in keep]
    for c in limited:
        (out_dir / c['file']).unlink()
    saved = [c for c in saved if c['file'] in keep]
    warning = None
    if len(saved) < max_frames:
        warning = f'유효 후보 부족: 요청 {max_frames}장, 실제 {len(saved)}장 (프레임 복제 없음)'
        print('  경고: ' + warning, flush=True)
    print(f'  프레임 제한 제외 {len(limited)}장 / 최종 {len(saved)}장', flush=True)
    print(f'  후보 {len(candidates)}장 / 흐림 제외 {len(rejected)}장 / 사용 {len(saved)}장', flush=True)
    (out_dir.parent / 'frames.json').write_text(json.dumps(
        {'video': str(video), 'video_fps': video_fps, 'extract_fps': fps,
         'total_video_frames': index, 'candidate_frames': len(candidates),
         'requested_frames': max_frames, 'valid_candidate_frames': valid_count,
         'selection': 'time_bins_sharpest_with_farthest_time_fill', 'warning': warning,
         'saved_frames': len(saved), 'rejected_frames': len(rejected), 'rejected': rejected,
         'limited_frames': len(limited), 'limited': limited, 'frames': saved},
        ensure_ascii=False, indent=2), encoding='utf-8')
    if len(saved) < 3:
        raise ValueError(f'추출한 프레임이 {len(saved)}장뿐입니다. 더 긴 영상을 넣어주세요.')
    return saved


def _has_pose(image):
    pose = image.has_pose
    return pose() if callable(pose) else pose


def _assert_fresh_reconstruction(work):
    work = Path(work)
    if (work / 'database.db').exists() or any(
            p.exists() and (not p.is_dir() or any(p.iterdir()))
            for p in (work / 'dense', work / 'sparse', work / 'selected_sparse')):
        raise FileExistsError('기존 3D 결과가 있습니다. 비교 실험은 새 출력 폴더를 사용하세요.')


def write_mvs_configuration(dense, reconstruction, frame_metadata, max_frames=MVS_MAX_FRAMES,
                            source_images=SOURCE_IMAGES):
    """Write a closed reference/source set for photometric and geometric passes.

    Every source is also a reference, so geometric consistency can find all
    required depth maps. fusion.cfg uses the same subset. Temporal selection is
    a proxy for view coverage, not a promise that all foot surfaces are visible.
    Official format / execution verified against COLMAP 4.2.1:
    https://github.com/colmap/colmap/blob/4.2.1/src/colmap/controllers/undistorters.cc
    https://github.com/colmap/colmap/blob/4.2.1/src/colmap/mvs/patch_match.cc
    https://github.com/colmap/colmap/blob/4.2.1/src/colmap/mvs/fusion.cc
    """
    dense = Path(dense)
    by_name = {im.name: im for im in reconstruction.images.values() if _has_pose(im)}
    if len(by_name) < 3:
        raise ValueError('MVS에는 등록된 서로 다른 프레임이 최소 3장 필요합니다.')
    if max_frames < 3 or source_images < 1:
        raise ValueError('MVS max_frames >= 3, source_images >= 1 이어야 합니다.')
    metadata = {c['file']: c for c in frame_metadata.get('frames', [])}
    candidates = []
    for index, name in enumerate(sorted(by_name)):
        # Names come from frame extraction; chronological names also work when
        # an external caller does not supply frames.json.
        candidates.append(metadata.get(name, {
            'file': name, 'frame_index': index, 'time_seconds': float(index), 'sharpness': 0.0}))
    chosen = select_frames(candidates, max_frames)
    names = [c['file'] for c in chosen]
    chosen_by_name = {c['file']: c for c in chosen}
    allowed = set(names)
    if len(allowed) != len(names):
        raise ValueError('MVS 프레임 목록에 중복 이름이 있습니다.')
    for name in names:
        if not (dense / 'images' / name).is_file():
            raise FileNotFoundError(f'MVS 왜곡 보정 이미지가 없습니다: {name}')

    point_ids = {}
    for name in names:
        points = set()
        for point in by_name[name].points2D:
            valid = point.has_point3D
            if valid() if callable(valid) else valid:
                points.add(int(point.point3D_id))
        point_ids[name] = points
    sources, shared_counts = {}, {}
    for name in names:
        overlaps = {other: len(point_ids[name] & point_ids[other]) for other in names if other != name}
        order = sorted(overlaps, key=lambda other: (
            -overlaps[other],
            abs(chosen_by_name[name]['time_seconds'] - chosen_by_name[other]['time_seconds']),
            chosen_by_name[other]['frame_index']))
        sources[name] = order[:min(source_images, len(names) - 1)]
        shared_counts[name] = {other: overlaps[other] for other in sources[name]}
    # Explicit closure validation avoids referencing uncomputed depth maps.
    if any(not src or len(src) != len(set(src)) or ref in src or not set(src) <= allowed
           for ref, src in sources.items()):
        raise ValueError('MVS reference/source 집합이 일관되지 않습니다.')
    stereo = dense / 'stereo'
    stereo.mkdir(parents=True, exist_ok=True)
    patch_lines = []
    for name in names:
        patch_lines.extend([name, ', '.join(sources[name])])
    (stereo / 'patch-match.cfg').write_text('\n'.join(patch_lines) + '\n', encoding='utf-8')
    (stereo / 'fusion.cfg').write_text('\n'.join(names) + '\n', encoding='utf-8')
    result = {
        'requested_mvs_frames': max_frames, 'actual_mvs_frames': len(names),
        'registered_frames_available': len(by_name), 'selected_frame_names': names,
        'selection_method': 'time_bins_sharpest_with_farthest_time_fill',
        'source_selection_method': 'shared_sparse_point_count_then_temporal_distance',
        'source_frames': sources, 'source_counts': {name: len(src) for name, src in sources.items()},
        'source_shared_point_counts': shared_counts,
        'source_pairs_without_shared_points': sum(n == 0 for counts in shared_counts.values() for n in counts.values()),
        'geometric_source_closure_checked': True,
    }
    (dense.parent / 'mvs_selection.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def reconstruct(frames_dir, work_dir, sfm_device='cuda', meter=None, matching='sequential',
                sequential_overlap=10, dense_max_size=DENSE_IMAGE_SIZE,
                mvs_max_frames=MVS_MAX_FRAMES, patchmatch_iterations=PATCHMATCH_ITERATIONS,
                patchmatch_window_step=PATCHMATCH_WINDOW_STEP, source_images=SOURCE_IMAGES,
                sift_device=None):
    import pycolmap
    work = Path(work_dir)
    if sift_device is not None:  # previous public keyword name
        sfm_device = sift_device
    _assert_fresh_reconstruction(work)
    meter = meter or Meter(work / 'metrics.json')
    if sfm_device not in ('cpu', 'cuda'):
        raise ValueError('sfm_device must be cpu or cuda')
    if matching not in ('sequential', 'exhaustive'):
        raise ValueError('matching must be sequential or exhaustive')
    if min(sequential_overlap, dense_max_size, patchmatch_iterations, patchmatch_window_step, source_images) < 1 or mvs_max_frames < 3:
        raise ValueError('매칭·MVS 설정은 양수이며 MVS 프레임 수는 최소 3이어야 합니다.')
    dense = work / 'dense'
    selected = work / 'selected_sparse'
    cuda = getattr(pycolmap, 'has_cuda', False)
    has_cuda = bool(cuda() if callable(cuda) else cuda)
    device_count = pycolmap.get_num_cuda_devices() if has_cuda else 0
    meter.data['environment'].update(pycolmap_version=getattr(pycolmap, '__version__', 'unknown'),
                                      pycolmap_has_cuda=has_cuda, cuda_device_count=device_count)
    meter.data['settings'].update(sfm_device=sfm_device, matching=matching,
                                  sequential_overlap=sequential_overlap, sfm_max_image_size=MAX_IMAGE_SIZE,
                                  sift_max_features=MAX_FEATURES, dense_max_image_size=dense_max_size,
                                  mvs_max_frames=mvs_max_frames, patchmatch_iterations=patchmatch_iterations,
                                  patchmatch_window_step=patchmatch_window_step,
                                  source_images=source_images, geometric_consistency=True,
                                  fusion_input_type='geometric')
    meter.save()
    if not has_cuda or device_count < 1:
        raise RuntimeError('CUDA 지원 pycolmap 과 GPU 가 필요합니다.')
    database, sparse = work / 'database.db', work / 'sparse'
    sparse.mkdir(parents=True, exist_ok=True)
    def extract(device):
        # A failed CUDA extraction may leave a partial feature DB. Start the
        # CPU attempt from the same images, with no partial descriptors mixed in.
        for suffix in ('', '-wal', '-shm'):
            path = Path(str(database) + suffix)
            if path.exists():
                path.unlink()
        pycolmap.extract_features(
            database, frames_dir, camera_mode=pycolmap.CameraMode.PER_FOLDER,
            reader_options={'camera_model': 'SIMPLE_RADIAL'},
            extraction_options={'max_image_size': MAX_IMAGE_SIZE,
                                'sift': {'max_num_features': MAX_FEATURES}}, device=device)

    def match(device):
        if matching == 'sequential':
            # COLMAP 4.2.1 SequentialPairingOptions. No hidden exhaustive retry.
            pycolmap.match_sequential(database, pairing_options={
                'overlap': sequential_overlap, 'quadratic_overlap': False, 'loop_detection': False}, device=device)
        else:
            pycolmap.match_exhaustive(database, device=device)

    def clear_partial_matches():
        # Keep successfully extracted features; rerun every matching pair on CPU.
        if database.is_file():
            with closing(sqlite3.connect(database)) as db, db:
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                for table in ('matches', 'two_view_geometries'):
                    if table in tables:
                        db.execute(f'DELETE FROM {table}')

    def run_sift_stage(name, operation, requested, before_retry=None):
        with meter.stage(name, device=requested) as record:
            record['requested_device'] = requested
            record['attempts'] = []
            devices = ['cuda', 'cpu'] if requested == 'cuda' else ['cpu']
            for attempt_index, device_name in enumerate(devices):
                if attempt_index and before_retry is not None:
                    before_retry()
                attempt = {'device': device_name}
                record['attempts'].append(attempt)
                started = time.perf_counter()
                try:
                    operation(getattr(pycolmap.Device, device_name))
                except Exception as exc:
                    attempt.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                                   wall_seconds=time.perf_counter() - started)
                    if device_name == 'cpu':
                        raise
                    warning = f'{name}: CUDA 실패 → CPU 재시도 ({type(exc).__name__}: {exc})'
                    meter.data.setdefault('warnings', []).append(warning)
                    print('  경고: ' + warning, flush=True)
                else:
                    attempt.update(status='ok', wall_seconds=time.perf_counter() - started)
                    record['device'] = device_name
                    record['cpu_fallback'] = attempt_index > 0
                    print(f'    {name}: {device_name.upper()} {attempt["wall_seconds"]:.1f}초', flush=True)
                    return device_name

    print(f'  [SfM 1/3] SIFT 특징 추출 ({sfm_device.upper()})', flush=True)
    used = run_sift_stage('sift_extraction', extract, sfm_device)
    print(f'  [SfM 2/3] {matching} 프레임 매칭 ({used.upper()})', flush=True)
    used_match = run_sift_stage(f'{matching}_matching', match, used, clear_partial_matches)
    meter.data['settings'].update(sift_extraction_device=used, sift_matching_device=used_match)
    meter.save()
    print('  [SfM 3/3] 카메라 위치와 희소 점군 추정', flush=True)
    total = len(list(Path(frames_dir).glob('*.jpg')))
    with meter.stage('sfm_mapping', device='cpu'):
        maps = pycolmap.incremental_mapping(database, frames_dir, sparse)
        if not maps:
            (work / 'registration.json').write_text(json.dumps(
                {'input_frames': total, 'registered_frames': 0, 'models': 0,
                 'registered_frame_names': [], 'model_registered_frames': [],
                 'matching': matching, 'sift_extraction_device': used, 'sift_matching_device': used_match,
                 'warnings': ['SfM에 등록된 프레임이 없습니다.']}, indent=2), encoding='utf-8')
            raise RuntimeError('SfM 에 실패했습니다. 발과 A4 주위를 겹치게 돌며 찍은 영상이 필요합니다.')
        rec = max(maps.values(), key=lambda r: sum(_has_pose(im) for im in r.images.values()))
        names = sorted(im.name for im in rec.images.values() if _has_pose(im))
        registered = len(names)
        selected.mkdir(exist_ok=True)
        rec.write(selected)
        registration_warnings = []
        ratio = registered / total if total else 0.0
        if ratio < 0.60:
            registration_warnings.append(
                f'선택된 최대 모델 등록률이 낮습니다: {registered}/{total} ({ratio:.1%}). '
                '영상의 일부만 복원되어 A4 검출 또는 발 전체 측정에 실패할 수 있습니다.')
        if len(maps) > 1:
            registration_warnings.append(
                f'SfM 모델이 {len(maps)}개로 분리되어 가장 큰 모델만 사용합니다. '
                '등록되지 않은 촬영 방향이 있을 수 있습니다.')
        if registration_warnings and matching == 'sequential':
            registration_warnings.append(
                '현재 sequential 매칭을 유지합니다. 원인 비교 시 --matching exhaustive로 별도 실행하세요.')
        meter.data.setdefault('warnings', []).extend(registration_warnings)
        for warning in registration_warnings:
            print('  경고: ' + warning, flush=True)
        (work / 'registration.json').write_text(json.dumps(
            {'input_frames': total, 'registered_frames': registered, 'registration_ratio': ratio,
             'models': len(maps), 'matching': matching, 'sequential_overlap': sequential_overlap,
             'sift_extraction_device': used, 'sift_matching_device': used_match,
             'registered_frame_names': names, 'warnings': registration_warnings,
             'model_registered_frames': [sum(_has_pose(im) for im in r.images.values()) for r in maps.values()]},
            ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'  등록된 프레임 {registered}/{total}', flush=True)

    print('  [MVS 1/3] 왜곡 보정', flush=True)
    with meter.stage('undistort', device='cpu'):
        pycolmap.undistort_images(dense, selected, frames_dir,
                                 undistort_options={'max_image_size': dense_max_size},
                                 num_patch_match_src_images=source_images)
    with meter.stage('mvs_selection', device='cpu'):
        frames_path = work / 'frames.json'
        frame_metadata = json.loads(frames_path.read_text(encoding='utf-8')) if frames_path.is_file() else {}
        mvs_selection = write_mvs_configuration(dense, rec, frame_metadata, max_frames=mvs_max_frames,
                                                source_images=source_images)
        meter.data['settings']['actual_mvs_frames'] = mvs_selection['actual_mvs_frames']
        meter.data['settings']['mvs_frame_names'] = mvs_selection['selected_frame_names']
        unshared = mvs_selection['source_pairs_without_shared_points']
        if unshared:
            warning = (f'MVS source 쌍 중 {unshared}쌍은 공통 SfM 점이 없습니다. '
                       '시간상 가까운 사진으로 채웠으므로 깊이 추정 품질을 확인하세요.')
            mvs_selection['warnings'] = [warning]
            (work / 'mvs_selection.json').write_text(
                json.dumps(mvs_selection, ensure_ascii=False, indent=2), encoding='utf-8')
            meter.data.setdefault('warnings', []).append(warning)
            print('  경고: ' + warning, flush=True)
        print(f'  MVS 대표 프레임 {mvs_selection["actual_mvs_frames"]}/{registered}장, source 최대 {source_images}장', flush=True)
    print('  [MVS 2/3] CUDA 깊이 추정 (patch match)', flush=True)
    with meter.stage('patchmatch', device='cuda'):
        pycolmap.patch_match_stereo(dense, options={'max_image_size': dense_max_size,
                                                   'num_iterations': patchmatch_iterations,
                                                   'window_step': patchmatch_window_step,
                                                   'geom_consistency': True, 'cache_size': 2.0})
    print('  [MVS 3/3] 깊이 융합 -> fused.ply', flush=True)
    fused = dense / 'fused.ply'
    with meter.stage('fusion', device='cpu'):
        pycolmap.stereo_fusion(fused, dense, input_type='geometric', output_type='ply',
                              options={'min_num_pixels': 3, 'use_cache': True, 'cache_size': 2.0,
                                       'max_image_size': dense_max_size})
        if not fused.is_file():
            raise RuntimeError('MVS 가 fused.ply 를 만들지 못했습니다.')
    return dense


def model_converter(argv):
    """`colmap model_converter --input_path A --output_path B --output_type TXT` 대체."""
    import pycolmap
    ap = argparse.ArgumentParser(prog='colmap model_converter')
    ap.add_argument('--input_path', required=True)
    ap.add_argument('--output_path', required=True)
    ap.add_argument('--output_type', default='TXT')
    a = ap.parse_args(argv)
    rec = pycolmap.Reconstruction(a.input_path)
    Path(a.output_path).mkdir(parents=True, exist_ok=True)
    if a.output_type.upper() == 'TXT':
        rec.write_text(a.output_path)
    else:
        rec.write(a.output_path)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:2] == ['colmap', 'model_converter']:
        return model_converter(argv[2:])
    ap = argparse.ArgumentParser(description='영상 -> 초당 N장 프레임 -> COLMAP dense')
    ap.add_argument('video')
    ap.add_argument('out_dir')
    ap.add_argument('--fps', type=float, default=4.0, help='초당 추출 장수 (기본 4)')
    ap.add_argument('--max-frames', type=int, default=MAX_FRAMES)
    ap.add_argument('--sfm-device', '--sift-device', dest='sfm_device', choices=['cpu', 'cuda'], default='cuda',
                    help='SIFT 추출·매칭: 기본 CUDA, 실패 시 CPU 재시도. MVS는 항상 CUDA.')
    ap.add_argument('--matching', choices=['sequential', 'exhaustive'], default='sequential')
    ap.add_argument('--sequential-overlap', type=int, default=10)
    ap.add_argument('--dense-max-size', type=int, default=DENSE_IMAGE_SIZE)
    ap.add_argument('--mvs-max-frames', type=int, default=MVS_MAX_FRAMES)
    ap.add_argument('--mvs-source-count', type=int, default=SOURCE_IMAGES)
    ap.add_argument('--patchmatch-iterations', type=int, default=PATCHMATCH_ITERATIONS)
    ap.add_argument('--patchmatch-window-step', type=int, default=PATCHMATCH_WINDOW_STEP)
    a = ap.parse_args(argv)
    if a.max_frames < 3:
        ap.error('--max-frames must be >= 3')
    if a.mvs_max_frames < 3 or min(a.sequential_overlap, a.dense_max_size,
                                  a.patchmatch_iterations, a.patchmatch_window_step, a.mvs_source_count) < 1:
        ap.error('MVS 프레임 수는 3 이상, 나머지 매칭·MVS 설정은 양수여야 합니다.')
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _assert_fresh_reconstruction(out)
    frames_dir = out / 'frames'
    meter = Meter(out / 'metrics.json', settings={
        'requested_frames': a.max_frames, 'extract_fps': a.fps, 'sfm_device': a.sfm_device,
        'matching': a.matching, 'sequential_overlap': a.sequential_overlap,
        'sfm_max_image_size': MAX_IMAGE_SIZE, 'sift_max_features': MAX_FEATURES,
        'dense_max_image_size': a.dense_max_size, 'source_images': a.mvs_source_count,
        'mvs_max_frames': a.mvs_max_frames, 'patchmatch_iterations': a.patchmatch_iterations,
        'patchmatch_window_step': a.patchmatch_window_step,
        'geometric_consistency': True})
    print(f'  영상에서 초당 {a.fps:g}장 프레임 추출', flush=True)
    try:
        with meter.stage('frame_extraction', device='cpu') as record:
            saved = extract_frames(a.video, frames_dir, a.fps, max_frames=a.max_frames)
            record['selected_frames'] = len(saved)
        print(f'  추출 {len(saved)}장', flush=True)
        dense = reconstruct(frames_dir, out, sfm_device=a.sfm_device, meter=meter,
                            matching=a.matching, sequential_overlap=a.sequential_overlap,
                            dense_max_size=a.dense_max_size, mvs_max_frames=a.mvs_max_frames,
                            patchmatch_iterations=a.patchmatch_iterations,
                            patchmatch_window_step=a.patchmatch_window_step,
                            source_images=a.mvs_source_count)
    except BaseException as exc:
        meter.data['status'] = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
        meter.data['error'] = f'{type(exc).__name__}: {exc}'
        meter.save()
        raise
    meter.data['status'] = 'ok'
    meter.save()
    print(f'  dense 폴더: {dense}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
