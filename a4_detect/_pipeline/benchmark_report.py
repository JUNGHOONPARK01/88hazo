#!/usr/bin/env python3
"""Standard-library exports for the controlled frame-count experiment.

All comparisons are differences from the improved 100-frame run, not accuracy estimates.
This module does not run inference and does not modify existing run artifacts.
"""
from __future__ import annotations

import csv
import base64
import html
import json
import math
from pathlib import Path
from urllib.parse import quote


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _recommendations(value):
    """Preserve order, including the rank within each situation."""
    report = _mapping(_mapping(value).get('report'))
    groups = _mapping(report.get('recommendations'))
    ranks = []
    for situation, items in groups.items():
        if not isinstance(items, list):
            continue
        for rank, item in enumerate(items, 1):
            item = _mapping(item)
            ranks.append({'situation': situation, 'rank': rank,
                          'id': item.get('id'), 'brand': item.get('brand'),
                          'model': item.get('model'),
                          'recommended_size_mm': _number(item.get('recommended_size_mm')),
                          'match_score': _number(item.get('match_score'))})
    summary = _mapping(report.get('summary'))
    labels = {key: summary.get(key) for key in
              ('foot_width_type', 'arch_type', 'base_size_mm', 'sock_label')}
    return ranks, labels


def _signature(ranks):
    return [(r.get('situation'), r.get('rank'), r.get('id'),
             r.get('recommended_size_mm')) for r in ranks]


def _positive(value):
    value = _number(value)
    return value is not None and value > 0


def comparison_rows(records):
    """Return one row per condition and length mode, preserving unavailable values."""
    rows = []
    for record in records:
        summary = _mapping(record.get('summary'))
        r2 = _mapping(summary.get('2d'))
        modes = _mapping(summary.get('modes'))
        mode_names = list(modes) or summary.get('length_modes') or record.get('length_modes') or ['unknown']
        if isinstance(mode_names, str):
            mode_names = [mode_names]
        frames = _mapping(record.get('frames'))
        registration = _mapping(record.get('registration'))
        settings = dict(_mapping(_mapping(record.get('metrics')).get('settings')))
        settings.update(_mapping(_mapping(record.get('video_metrics')).get('settings')))
        mvs = _mapping(record.get('mvs')) or _mapping(record.get('mvs_selection'))
        source_counts = [_number(v) for v in _mapping(mvs.get('source_counts')).values()]
        source_counts = [v for v in source_counts if v is not None]
        actual_mvs = _number(mvs.get('actual_mvs_frames'))
        if actual_mvs is None:
            actual_mvs = _number(settings.get('actual_mvs_frames'))
        selected = _number(frames.get('saved_frames'))
        registered = _number(registration.get('registered_frames'))
        input_frames = _number(registration.get('input_frames'))
        denominator = input_frames if input_frames is not None else selected
        ratio = registered / denominator if registered is not None and _positive(denominator) else None
        for mode in mode_names:
            result = _mapping(modes.get(mode))
            raw = _mapping(result.get('raw_3d'))
            calibration = _mapping(result.get('calibration'))
            after = _mapping(calibration.get('after_calibration'))
            final = _mapping(calibration.get('final'))
            profile = _mapping(result.get('foot_profile'))
            measurements = _mapping(_mapping(result.get('3d')).get('measurements'))
            segmentation = _mapping(measurements.get('segmentation'))
            outline = _mapping(result.get('outline_cleanup'))
            ranks, labels = _recommendations(_mapping(record.get('recommendations')).get(mode))
            instep = _number(final.get('instep_height_mm'))
            if instep is None:
                instep = _number(profile.get('instep_height_mm'))
            row = {
                'condition_id': record.get('condition_id'), 'repeat': record.get('repeat'),
                'sfm_device': record.get('sfm_device'), 'mode': mode,
                'sift_extraction_device_actual': registration.get('sift_extraction_device'),
                'sift_matching_device_actual': registration.get('sift_matching_device'),
                'requested_frames': record.get('requested_frames'),
                'selected_frames': selected, 'registration_input_frames': input_frames,
                'registered_frames': registered, 'registration_ratio': ratio,
                'sfm_models': _number(registration.get('models')),
                'candidate_frames': _number(frames.get('candidate_frames')),
                'rejected_frames': _number(frames.get('rejected_frames')),
                'condition_status': summary.get('status') or 'NO_SUMMARY',
                'mode_status': result.get('status') or 'UNAVAILABLE',
                'returncode': record.get('returncode'),
                'pipeline_wall_seconds': _number(record.get('pipeline_wall_seconds')),
                'shared_2d_wall_seconds': _number(record.get('shared_2d_wall_seconds')),
                'shared_2d_reused': record.get('shared_2d_reused'),
                'two_d_strategy': record.get('two_d_strategy'),
                'estimated_standalone_pipeline_seconds': _number(record.get('estimated_standalone_pipeline_seconds')),
                'report_wall_seconds': _number(record.get('report_wall_seconds')),
                'matching': settings.get('matching'),
                'sequential_overlap': _number(settings.get('sequential_overlap')),
                'dense_max_image_size': _number(settings.get('dense_max_image_size')),
                'patchmatch_iterations': _number(settings.get('patchmatch_iterations')),
                'patchmatch_window_step': _number(settings.get('patchmatch_window_step')),
                'mvs_max_frames': _number(settings.get('mvs_max_frames')),
                'actual_mvs_frames': actual_mvs,
                'source_images': _number(settings.get('source_images')),
                'actual_source_count_min': min(source_counts) if source_counts else None,
                'actual_source_count_max': max(source_counts) if source_counts else None,
                'geometric_consistency': settings.get('geometric_consistency'),
                'length_2d_mm': _number(r2.get('length_mm')),
                'width_2d_mm': _number(r2.get('width_mm')),
                'arch_label': r2.get('arch_label'), 'arch_status': r2.get('arch_status'),
                'raw_length_3d_mm': _number(raw.get('length_mm')),
                'raw_width_3d_mm': _number(raw.get('width_mm')),
                'raw_dorsum_height_mm': _number(raw.get('midfoot_dorsum_height_mm')),
                'calibrated_length_mm': _number(after.get('length_mm')),
                'calibrated_width_mm': _number(after.get('width_mm')),
                'final_instep_height_mm': instep,
                'scale_length_x': _number(calibration.get('scale_length_x')),
                'scale_width_y': _number(calibration.get('scale_width_y')),
                'scale_height_z': _number(calibration.get('scale_height_z')),
                'scale_mode': summary.get('scale_mode') or record.get('scale_mode'),
                'calibration_policy': calibration.get('policy'),
                'outline_cleanup_status': outline.get('status'),
                'outline_removed_points': _number(outline.get('removed_points')),
                'outline_input_points': _number(outline.get('input_points')),
                'outline_cleanup_reason': outline.get('reason'),
                'foot_points': _number(segmentation.get('foot_points')),
                'recommendations': ranks, 'recommendation_labels': labels,
                'run_dir': record.get('run_dir'),
                'errors': record.get('errors') or [],
                'warning': calibration.get('warning') or result.get('calibration_skipped_reason'),
                'failure_reason': result.get('error') or result.get('calibration_skipped_reason') or measurements.get('reason')
                                  or _mapping(summary.get('video')).get('error'),
            }
            row['selected_count_matches_request'] = (selected == row['requested_frames']) if selected is not None else None
            row['eligible_for_speedup'] = bool(
                row['condition_status'] == 'OK' and row['mode_status'] == 'OK'
                and record.get('returncode') == 0 and calibration
                and row['selected_count_matches_request'] is True
                and all(_positive(row[key]) for key in
                        ('raw_length_3d_mm', 'raw_width_3d_mm', 'raw_dorsum_height_mm',
                         'final_instep_height_mm', 'pipeline_wall_seconds')))
            rows.append(row)

    baselines = {}
    for row in rows:
        if row['requested_frames'] == 100:
            key = (row['repeat'], row['mode'], row['sfm_device'])
            if key in baselines:
                # Ambiguous duplicate baselines must not silently pick one.
                baselines[key] = None
            else:
                baselines[key] = row
    for row in rows:
        baseline = baselines.get((row['repeat'], row['mode'], row['sfm_device']))
        row['baseline_condition_id'] = baseline['condition_id'] if baseline else None
        row['speedup_vs_100'] = None
        row['time_change_percent_vs_100'] = None
        actual_device_keys = ('sift_extraction_device_actual', 'sift_matching_device_actual')
        row['actual_devices_match_baseline'] = (
            all(row.get(k) == baseline.get(k) for k in actual_device_keys)
            if baseline and all(row.get(k) and baseline.get(k) for k in actual_device_keys) else None)
        if baseline and baseline['eligible_for_speedup'] and row['eligible_for_speedup'] and row['actual_devices_match_baseline'] is True:
            row['speedup_vs_100'] = baseline['pipeline_wall_seconds'] / row['pipeline_wall_seconds']
            row['time_change_percent_vs_100'] = 100 * (row['pipeline_wall_seconds'] / baseline['pipeline_wall_seconds'] - 1)
        for key in ('raw_length_3d_mm', 'raw_width_3d_mm', 'raw_dorsum_height_mm', 'final_instep_height_mm'):
            first = baseline.get(key) if baseline else None
            row[key + '_delta_vs_100'] = row[key] - first if row[key] is not None and first is not None else None
        row['recommendation_changed_vs_100'] = None
        row['recommendation_labels_changed_vs_100'] = None
        if baseline and row['recommendations'] and baseline['recommendations']:
            row['recommendation_changed_vs_100'] = _signature(row['recommendations']) != _signature(baseline['recommendations'])
            row['recommendation_labels_changed_vs_100'] = row['recommendation_labels'] != baseline['recommendation_labels']
    return _clean(rows)


def stage_rows(records):
    rows = []
    for record in records:
        for scope, metric_key in (('pipeline', 'metrics'), ('video', 'video_metrics')):
            metric = _mapping(record.get(metric_key))
            for stage in metric.get('stages') or []:
                stage = _mapping(stage)
                rows.append({'condition_id': record.get('condition_id'), 'repeat': record.get('repeat'),
                             'requested_frames': record.get('requested_frames'),
                             'sfm_device': record.get('sfm_device'), 'scope': scope,
                             'stage': stage.get('name'), 'wall_seconds': _number(stage.get('wall_seconds')),
                             'status': stage.get('status'), 'device': stage.get('device'),
                             'gpu_peak_used_mib': _number(_mapping(stage.get('gpu_memory')).get('peak_used_mib')),
                             'gpu_memory_samples': _number(_mapping(stage.get('gpu_memory')).get('sample_count')),
                             'error': stage.get('error')})
        for name, field in (('pipeline_subprocess', 'pipeline_wall_seconds'),
                            ('detailed_report_export', 'report_wall_seconds')):
            rows.append({'condition_id': record.get('condition_id'), 'repeat': record.get('repeat'),
                         'requested_frames': record.get('requested_frames'),
                         'sfm_device': record.get('sfm_device'), 'scope': 'benchmark',
                         'stage': name, 'wall_seconds': _number(record.get(field)),
                         'status': record.get('report_status') if name == 'detailed_report_export' else
                                   ('OK' if record.get('returncode') == 0 else 'PROCESS_FAILED'),
                         'device': None, 'error': None})
    return _clean(rows)


def _csv(path, rows, empty_fields):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or empty_fields
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def _fmt(value, digits=2):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return '예' if value else '아니오'
    if isinstance(value, float):
        return f'{value:.{digits}f}' if math.isfinite(value) else '—'
    return html.escape(str(value))


def _link(root, target, label):
    if not target:
        return ''
    path = Path(target)
    if not path.is_absolute():
        path = root / path
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return ''
    if not path.is_file():
        return ''
    return f'<a href="{html.escape(quote(relative, safe="/"))}">{html.escape(label)}</a>'


def _table(rows, columns):
    result = ['<div class="scroll"><table><thead><tr>']
    result.extend(f'<th>{html.escape(label)}</th>' for key, label in columns)
    result.append('</tr></thead><tbody>')
    for row in rows:
        result.append('<tr>')
        result.extend(f'<td>{_fmt(row.get(key))}</td>' for key, label in columns)
        result.append('</tr>')
    result.append('</tbody></table></div>')
    return ''.join(result)


def _html(root, records, rows, stages, warnings=None):
    out = ['<!doctype html><html lang="ko"><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>발 측정 프레임 비교</title><style>',
           'body{font:15px/1.6 system-ui,sans-serif;margin:30px auto;padding:0 20px;max-width:1500px;color:#202b36;background:#fafcfe}',
           'h1,h2,h3{line-height:1.3}h2{margin-top:38px}table{border-collapse:collapse;min-width:800px;width:100%;background:white}',
           'th,td{padding:9px 12px;border-bottom:1px solid #dce3eb;text-align:left;white-space:nowrap}th{background:#edf2f8}',
           '.scroll{overflow:auto}.note{padding:14px 18px;border-left:4px solid #3973b7;background:#eaf2fc}',
           'a{color:#125bac}details{margin:16px 0;background:white;border:1px solid #dce3eb;padding:14px;border-radius:8px}',
           '.gallery{display:flex;flex-wrap:wrap;gap:12px}.gallery figure{margin:0;max-width:460px}.gallery img{width:100%;border:1px solid #ddd}',
           'pre{white-space:pre-wrap;word-break:break-word}small{color:#566273}</style><body>',
           '<h1>영상 프레임 100장 실행 결과</h1>',
           '<div class="note">SfM 입력 프레임 100장으로 실행한 결과입니다. 60·40장 조건은 실행하지 않습니다. 기존 표 형식을 유지하므로 정상 결과에서 자기 자신 대비 속도비는 1, 치수 차이는 0입니다. 원본 코드 대비 개선율이나 실측 정확도를 뜻하지 않습니다. '
           '공통 2D 처리는 한 번만 실행합니다. 조건 처리시간은 공통 2D를 재사용하는 파이프라인 subprocess의 실측 경과시간이며 설치·업로드·공통 2D·상세 보고서·압축 시간은 제외합니다. '
           '공통 2D 준비 실패로 독립 처리로 전환된 조건(fallback_independent)은 조건 처리시간에 2D가 포함되므로 2D 재사용 여부를 함께 확인하세요. '
           '1조건 전체 환산시간은 공통 2D 시간과 조건 처리시간을 더한 추정치이고, 독립 실행을 직접 측정한 값이 아닙니다. '
           '3D까지 정상 완료하고 요청 장수가 실제 선택 장수와 같으며, 실제 SIFT 추출·매칭 장치도 같은 실행끼리만 속도비를 계산합니다. 빈 값은 측정 불가이며 0을 뜻하지 않습니다.</div>',
           '<p>' + ' · '.join(filter(None, [_link(root, root / 'comparison.csv', '비교 CSV'),
                 _link(root, root / 'comparison.json', '비교 JSON'),
                 _link(root, root / 'stage_times.csv', '단계별 시간 CSV'),
                 _link(root, root / 'shared_2d_record.json', '공통 2D 기록')])) + '</p>',
           '<h2>실행시간과 등록 상태</h2>']
    if warnings:
        out.append('<p class="note">' + '<br>'.join(html.escape(str(x)) for x in warnings) + '</p>')
    out.append(_table(rows, [('condition_id', '조건'), ('repeat', '반복'), ('sfm_device', 'SIFT'), ('mode', '길이 방식'),
                            ('condition_status', '전체 상태'), ('mode_status', '3D 방식 상태'), ('returncode', '반환 코드'),
                            ('requested_frames', '요청 장수'), ('selected_frames', '실제 선택'), ('registered_frames', '등록'),
                            ('registration_ratio', '등록 비율'), ('sfm_models', '복원 모델 수'),
                            ('pipeline_wall_seconds', '조건 처리 실측(초)'),
                            ('shared_2d_wall_seconds', '공통 2D 실측(초)'), ('shared_2d_reused', '2D 재사용'),
                            ('two_d_strategy', '2D 처리 방식'),
                            ('estimated_standalone_pipeline_seconds', '1조건 전체 환산·추정(초)'),
                            ('report_wall_seconds', '상세 보고서 실측(초)'),
                            ('speedup_vs_100', '100장 대비 속도비'), ('time_change_percent_vs_100', '시간 변화(%)')]))
    out.extend(['<p><small>속도비 = 개선 후 100장 조건 처리시간 ÷ 해당 조건 처리시간(공통 2D 제외). 1보다 크면 빨라진 실행입니다. '
                '전체 상태 OK도 물리적 치수의 정확성을 보장하지 않습니다. 같은 조건의 pca/a4 행에는 동일한 전체 실행시간이 표시됩니다.</small></p>',
                '<h2>동일하게 적용한 개선 설정</h2>'])
    out.append(_table(rows, [('condition_id', '조건'), ('mode', '방식'), ('matching', '매칭'),
                            ('sift_extraction_device_actual', '실제 SIFT 추출 장치'),
                            ('sift_matching_device_actual', '실제 매칭 장치'),
                            ('actual_devices_match_baseline', '100장과 실제 장치 동일'),
                            ('sequential_overlap', '순차 매칭 overlap'),
                            ('dense_max_image_size', 'Dense 최대 변(px)'),
                            ('patchmatch_iterations', 'PatchMatch 반복'),
                            ('patchmatch_window_step', 'PatchMatch window step'),
                            ('mvs_max_frames', 'MVS 최대 장수'), ('actual_mvs_frames', 'MVS 실제 장수'),
                            ('source_images', 'Source 상한'), ('actual_source_count_min', '실제 Source 최소'),
                            ('actual_source_count_max', '실제 Source 최대'), ('geometric_consistency', '기하 일관성')]))
    out.append('<p><small>SfM 프레임은 카메라 위치 추정에, MVS 프레임은 밀집 점군 생성에 사용됩니다. '
               '실제 MVS 장수와 Source 수는 등록 성공 및 선택 결과에 따라 상한보다 작을 수 있습니다.</small></p>')
    out.extend([
                '<h2>측정 결과와 100장 대비 차이</h2>'])
    out.append(_table(rows, [('condition_id', '조건'), ('mode', '방식'), ('length_2d_mm', '2D 길이(mm)'),
                            ('width_2d_mm', '2D 폭(mm)'), ('raw_length_3d_mm', '원래 3D 길이(mm)'),
                            ('raw_width_3d_mm', '원래 3D 폭(mm)'), ('raw_dorsum_height_mm', '원래 발등 높이(mm)'),
                            ('calibrated_length_mm', '보정 길이(mm)'), ('calibrated_width_mm', '보정 폭(mm)'),
                            ('calibration_policy', '보정 방식'),
                            ('scale_height_z', 'Z 배율'), ('final_instep_height_mm', '최종 발등 높이(mm)'),
                            ('raw_length_3d_mm_delta_vs_100', '원래 길이 차이(mm)'),
                            ('raw_width_3d_mm_delta_vs_100', '원래 폭 차이(mm)'),
                            ('raw_dorsum_height_mm_delta_vs_100', '원래 높이 차이(mm)'),
                            ('final_instep_height_mm_delta_vs_100', '최종 높이 차이(mm)'), ('foot_points', '발 점군 점 수')]))
    out.append('<h2>윤곽 정리와 실패 사유</h2>')
    out.append(_table(rows, [('condition_id', '조건'), ('mode', '방식'),
                            ('outline_cleanup_status', '2D 윤곽 정리'),
                            ('outline_removed_points', '제거한 점 수'),
                            ('outline_input_points', '정리 전 점 수'),
                            ('outline_cleanup_reason', '윤곽 정리 생략 사유'),
                            ('failure_reason', '측정 실패·보정 생략 사유')]))
    out.append('<p><small>최종 추천에 쓰는 길이·폭은 공통 2D 값이므로 이 두 값만으로 3D 품질을 평가할 수 없습니다. 길이 비율 보정에서는 3D 폭이 2D 폭과 다를 수 있습니다. '
               '발등 표면·발가락·뒤꿈치의 누락과 이상점을 조건별 이미지·점군으로 함께 확인하세요.</small></p><h2>추천 변화</h2>')
    out.append(_table(rows, [('condition_id', '조건'), ('mode', '방식'), ('arch_label', '아치'),
                            ('recommendation_changed_vs_100', '모델·순위·사이즈 변화'),
                            ('recommendation_labels_changed_vs_100', '진단·기본 사이즈 변화')]))
    for row in rows:
        out.append(f'<details><summary>{_fmt(row["condition_id"])} / {_fmt(row["mode"])} 추천 상세</summary>')
        if row['recommendations']:
            out.append(_table(row['recommendations'], [('situation', '상황'), ('rank', '순위'), ('id', 'ID'),
                              ('brand', '브랜드'), ('model', '모델'), ('recommended_size_mm', '권장 사이즈(mm)'), ('match_score', '적합도')]))
        else:
            out.append('<p>추천 결과가 없습니다.</p>')
        out.append('</details>')
    out.append('<h2>단계별 시간</h2><p><small>shared_2d는 공통 2D 준비를 한 번 기록한 행입니다. 공통 2D 전체시간과 그 내부 단계, '
               'pipeline의 영상 전체 단계와 video의 내부 단계는 서로 중첩됩니다. '
               '이 표의 모든 행을 더해 전체시간으로 사용하지 마세요. 상세 환경·GPU/VRAM 기록은 조건별 metrics.json에 저장됩니다.</small></p>')
    out.append(_table(stages, [('condition_id', '조건'), ('scope', '범위'), ('stage', '단계'),
                              ('wall_seconds', '시간(초)'), ('status', '상태'), ('device', '장치'),
                              ('gpu_peak_used_mib', '관측 GPU 메모리 최대(MiB)'),
                              ('gpu_memory_samples', '메모리 관측 횟수'), ('error', '오류')]))
    out.append('<h2>조건별 산출물과 진단 이미지</h2>')
    for record in records:
        out.append(f'<details><summary>{_fmt(record.get("condition_id"))}</summary>')
        run = Path(record['run_dir']) if record.get('run_dir') else None
        output = Path(record['output_dir']) if record.get('output_dir') else None
        links = []
        if output:
            links.append(_link(root, output / 'run_log.txt', '실행 로그'))
        if run and run.is_dir():
            for filename, label in [('summary.json', '측정 JSON'), ('metrics.json', '전체 단계·환경'),
                                    ('0_video/metrics.json', '3D 복원 단계·환경'), ('0_video/frames.json', '선택 프레임'),
                                    ('0_video/mvs_selection.json', 'MVS 선택·Source 연결'),
                                    ('0_video/registration.json', '등록 프레임'), ('report.html', '상세 보고서')]:
                links.append(_link(root, run / filename, label))
            for ply in sorted(run.glob('2_3d_*/*/foot*mm.ply')):
                links.append(_link(root, ply, str(ply.relative_to(run))))
            out.append('<p>' + ' · '.join(filter(None, links)) + '</p><div class="gallery">')
            for picture in sorted(run.glob('2_3d_*/*/result.png')):
                link = _link(root, picture, str(picture.relative_to(run)))
                if link:
                    data = base64.b64encode(picture.read_bytes()).decode('ascii')
                    out.append(f'<figure><img loading="lazy" src="data:image/png;base64,{data}" alt="3D 진단 이미지"><figcaption>{link}</figcaption></figure>')
            out.append('</div>')
        else:
            out.append('<p>' + ' · '.join(filter(None, links)) + '</p><p>측정 결과 폴더가 생성되지 않았습니다.</p>')
        if record.get('errors'):
            out.append('<pre>' + html.escape(json.dumps(_clean(record['errors']), ensure_ascii=False, indent=2)) + '</pre>')
        out.append('</details>')
    out.append('</body></html>')
    return ''.join(out)


def build_comparison(root: Path, records: list[dict]) -> dict:
    """Write comparison.csv/json/html and stage_times.csv; return their Path objects."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    records = _clean(records)
    rows = comparison_rows(records)
    stages = stage_rows(records)
    warnings = []
    shared_path = root / 'shared_2d_record.json'
    if shared_path.is_file():
        try:
            shared = json.loads(shared_path.read_text(encoding='utf-8-sig'))
            if not isinstance(shared, dict):
                raise ValueError('공통 2D 기록이 JSON 객체가 아닙니다.')
            shared = dict(shared, condition_id='shared_2d', requested_frames=None,
                          repeat=None, two_d_strategy='shared_preparation')
            common_stages = []
            for stage in stage_rows([shared]):
                if stage['stage'] == 'detailed_report_export':
                    continue
                stage['scope'] = 'shared_2d'
                common_stages.append(stage)
            stages = common_stages + stages
        except (OSError, ValueError, TypeError) as exc:
            warnings.append(f'공통 2D 단계 기록을 읽지 못해 단계별 표에서 제외했습니다: {exc}')
    paths = {name: root / name for name in ('comparison.csv', 'comparison.json', 'comparison.html', 'stage_times.csv')}
    _csv(paths['comparison.csv'], rows, ['condition_id', 'mode', 'condition_status'])
    _csv(paths['stage_times.csv'], stages, ['condition_id', 'scope', 'stage', 'wall_seconds'])
    payload = {'schema_version': 1,
               'baseline': 'Improved pipeline with 100 requested SfM frames, matched repeat / mode / SIFT device; not the original pipeline.',
               'interpretation': 'Differences are not accuracy. Condition processing excludes shared 2D/install/upload/report/ZIP. Standalone-equivalent time is an estimate (shared 2D + condition processing), not a measured independent run. Missing values are null.',
               'report_warnings': warnings,
               'rows': rows, 'stages': stages,
               'conditions': [{k: v for k, v in record.items() if k not in ('summary', 'frames', 'recommendations')}
                              for record in records]}
    paths['comparison.json'].write_text(json.dumps(_clean(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    paths['comparison.html'].write_text(_html(root, records, rows, stages, warnings), encoding='utf-8')
    return paths
