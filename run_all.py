#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""발 측정 통합 실행: 2D 길이/폭 -> (영상 -> COLMAP dense) -> 3D -> 2D 기준 3D 보정 -> 신발 추천

원본 프로그램(FootFrame.py, auto_foot_a4.py, shoe_recommender.py)은 수정하지 않고 그대로 호출합니다.
  1단계  FootFrame.py        : 좌측 2장 + 우측 2장 + 상단 2장 사진으로 2D 길이/발볼(폭) + YOLO 아치
                               (좌·우측 4장은 FootFrame 의 측면 사진으로 함께 들어감)
  0단계  video_to_dense.py   : 영상에서 초당 5장 프레임 추출 -> COLMAP SfM + MVS -> dense 폴더
  2단계  auto_foot_a4.py     : dense 점군에서 A4 배율·정렬, 발 점군 분리
  3단계  (이 파일)            : 3D 발 점군을 2D 길이/폭에 맞게 배율 보정 후 발등 높이 재계산
  4단계  shoe_recommender.py : 2D 길이/폭 + 보정된 3D 발등 높이 + 아치로 신발 추천

촬영 방식 고정: 뒤꿈치를 A4 짧은 변 끝에 맞춰 찍습니다.

3D 길이 측정 방식 (--length-mode, 기본 both = 두 방식을 따로 계산해 둘 다 저장)
  pca : 3D 길이·폭 모두 PCA 좌표 (auto_foot_a4.foot_measurement_frame)
        길이 = PCA X 최소~최대 (절사 없음), 폭 = 5mm 구간 최대 폭
  a4  : 3D 길이 = A4 뒤꿈치 변 ~ 가장 앞 발끝 점 (A4 긴 변 방향, 절사 없음)
        auto_foot_a4 를 --length-reference heel_edge 로 실행 (발이 A4와 15도 이내로 나란해야 함)
        폭·높이는 PCA 좌표
  공통: 길이 배율 sx = 2D 길이 / 3D 길이, 폭 배율 sy = 2D 폭 / 3D 폭,
        높이(Z) 배율 = sqrt(sx*sy) (기본 --height-scale mean, 끄려면 none)
        보정 점군을 다시 재서 발등 높이를 얻습니다. 최종 길이/폭은 2D 값입니다.

실행 예
  python3 run_all.py --left l1.jpg l2.jpg --right r1.jpg r2.jpg --top t1.jpg t2.jpg --video foot.mp4
  python3 run_all.py ... --dense /path/to/dense/0            # 이미 만든 dense 사용
  python3 run_all.py ... --aligned /path/to/scene_a4_mm.ply  # 기존 A4 정렬 점군 사용
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------
# 1단계: 2D (FootFrame.py)
# ---------------------------------------------------------------------
def run_2d(args, out):
    import FootFrame

    # 좌측 2장 + 우측 2장을 FootFrame 의 측면(side) 사진으로, 상단 2장을 위쪽(top) 사진으로 넣음
    argv = ['--output', str(out / '1_2d'),
            '--top', *map(str, args.top), '--side', *map(str, [*args.left, *args.right])]
    if args.weights:
        argv += ['--weights', str(args.weights)]
    if args.no_arch:
        argv.append('--no-arch')
    if args.no_show:
        argv.append('--no-display')
    if args.validate:
        argv.append('--validate')

    print('\n========== [1/4] 2D 발 길이/폭 측정 (FootFrame) ==========', flush=True)
    record = FootFrame.main(argv)
    length = record['measurement_mm']['length']
    width = record['measurement_mm']['width']
    arch = record.get('arch', {})
    return dict(length_mm=length, width_mm=width,
                arch_label=arch.get('label'),          # 'low' / 'normal' / 'high' / None
                arch_status=arch.get('status'),
                results_json=str((out / '1_2d' / 'results.json').resolve()))


# ---------------------------------------------------------------------
# 0단계: 영상 -> 초당 5장 프레임 -> COLMAP dense (video_to_dense.py)
# ---------------------------------------------------------------------
def run_video(args, out):
    print(f'\n========== [영상] 초당 {args.fps:g}장 프레임 추출 -> COLMAP dense 복원 ==========', flush=True)
    work = out / '0_video'
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME')}
    env['PYTHONNOUSERSITE'] = '1'
    cmd = [args.colmap_python, str(ROOT / 'video_to_dense.py'), str(args.video), str(work),
           '--fps', str(args.fps)]
    try:
        code = subprocess.run(cmd, env=env).returncode
    except OSError as exc:
        return None, f'영상 3D 복원 실행 실패: {exc}'
    dense = work / 'dense'
    if code != 0 or not (dense / 'fused.ply').is_file():
        return None, f'영상 3D 복원 실패 (종료 코드 {code}). 0_video 폴더와 위 로그를 확인하세요.'
    return dense, None


# ---------------------------------------------------------------------
# 2단계: 3D (auto_foot_a4.py)
# ---------------------------------------------------------------------
def run_3d(args, out, mode, dense=None, aligned=None):
    import auto_foot_a4

    parent = out / f'2_3d_{mode}'
    parent.mkdir(parents=True, exist_ok=True)
    # pca: PCA 점 범위만 사용 / a4: A4 뒤꿈치 변 기준 길이(heel_edge)를 auto_foot_a4 가 함께 계산
    reference = 'heel_edge' if mode == 'a4' else 'observed'
    argv = ['auto_foot_a4.py', '--output', str(parent), '--length-reference', reference]
    if reference == 'heel_edge':
        argv += ['--heel-edge', 'auto']
    argv += ['--aligned', str(aligned)] if aligned else ['--dense', str(dense)]
    if args.no_show:
        argv.append('--no-show')

    title = 'PCA 방식' if mode == 'pca' else 'A4 뒤꿈치 기준 방식'
    print(f'\n========== [2/4] 3D 발 측정 (auto_foot_a4, {title}) ==========', flush=True)
    saved = sys.argv
    sys.argv = argv
    try:
        code = auto_foot_a4.main()
    finally:
        sys.argv = saved

    runs = sorted(p for p in parent.iterdir() if p.is_dir())
    run_dir = runs[-1] if runs else None
    measurements = None
    if run_dir is not None and (run_dir / 'measurements.json').is_file():
        measurements = json.loads((run_dir / 'measurements.json').read_text(encoding='utf-8'))
    return dict(exit_code=code, run_dir=run_dir, measurements=measurements)


# ---------------------------------------------------------------------
# 3단계: 3D 점군을 2D 길이/폭에 맞춤
# ---------------------------------------------------------------------
def pca_measure(q):
    """PCA 측정 좌표 q에서 길이/폭/중족부 높이 (auto_foot_a4.measure()와 같은 정의).

    단, 발끝·뒤꿈치(PCA 길이축 양 끝) 백분위 절사는 하지 않습니다.
      - 길이: PCA X 최소~최대 범위 (점 제거/절사 없음)
      - 폭: 길이축 5mm 구간마다 PCA Y 1~99% 폭의 최댓값 (원래 정의 그대로)
      - 높이: 길이 중앙 +/-4mm 구간 Z의 95 백분위 (원래 정의 그대로)
    """
    xmin, xmax = float(q[:, 0].min()), float(q[:, 0].max())
    length = xmax - xmin
    widths = []
    for a in np.arange(xmin, xmax, 5.):
        section = q[(q[:, 0] >= a) & (q[:, 0] < a + 5)]
        if len(section) >= 20:
            widths.append(float(np.diff(np.percentile(section[:, 1], [1, 99]))[0]))
    if not widths:
        raise ValueError('PCA 폭을 계산할 단면 점이 부족합니다.')
    mid = (xmin + xmax) / 2
    section = q[np.abs(q[:, 0] - mid) < 4]
    height = float(np.percentile(section[:, 2], 95)) if len(section) >= 30 else None
    return dict(length_mm=round(length, 1), width_mm=round(max(widths), 1),
                midfoot_dorsum_height_mm=round(height, 1) if height is not None else None,
                definitions={'length': 'PCA X min-max extent, no toe/heel percentile trimming',
                             'width': 'maximum PCA Y 1-99 percentile width in 5 mm PCA X bins',
                             'height': '95th percentile Z within +/-4 mm of PCA mid-length'})


def a4_heel_length(p, heel_x):
    """A4 좌표 p 에서 A4 뒤꿈치 변(heel_x = -148.5 또는 +148.5) ~ 가장 앞 발끝 점 거리 (절사 없음)."""
    toe_x = float(p[:, 0].max()) if heel_x < 0 else float(p[:, 0].min())
    return abs(toe_x - heel_x), toe_x


def calibrate_3d_to_2d_a4(result_3d, length_2d, width_2d, height_scale='mean'):
    """A4 뒤꿈치 기준 방식: 길이는 A4 뒤꿈치 변~발끝(A4 X), 폭·높이는 PCA 좌표.

    길이(A4 X)와 폭(PCA Y)의 축이 달라 한 번에 정확히 맞출 수 없으므로,
    PCA 길이축(뒤꿈치 변 기준)과 PCA 폭축(발 중앙 기준)의 배율을 몇 번 반복해 두 값을 동시에 2D에 맞춥니다.
    """
    m = result_3d['measurements']
    run_dir = result_3d['run_dir']
    if m is None or m.get('status') != 'UNVALIDATED_ESTIMATE':
        reason = (m or {}).get('reason', '3D 측정 결과 없음')
        return None, f'3D 측정 실패로 보정하지 않음: {reason}'
    heel_x = m.get('heel_reference_x_mm')
    if heel_x is None:
        return None, 'A4 뒤꿈치 변 위치(heel_reference_x_mm)가 없어 보정하지 않음'
    ply = run_dir / 'foot_candidate_mm.ply'
    if not ply.is_file():
        return None, '3D 발 후보 점군(foot_candidate_mm.ply)이 없어 보정하지 않음'
    import open3d as o3d
    import auto_foot_a4

    cloud = o3d.io.read_point_cloud(str(ply))
    p = np.asarray(cloud.points).copy()                  # A4 좌표
    q, rot = auto_foot_a4.foot_measurement_frame(p)      # PCA 측정 좌표

    pca_before = pca_measure(q)
    length_3d, toe_before = a4_heel_length(p, heel_x)
    width_3d = pca_before['width_mm']

    # 기준점: 길이는 A4 뒤꿈치 변(발 중앙선 위)을 PCA 좌표로 옮긴 점, 폭은 발 Y 범위 중앙
    anchor_x = float((np.array([heel_x, float(np.median(p[:, 1])), 0.0]) @ rot)[0])
    anchor_y = float((q[:, 1].min() + q[:, 1].max()) / 2)

    def apply(sx, sy, sz):
        q2 = q.copy()
        q2[:, 0] = anchor_x + (q[:, 0] - anchor_x) * sx
        q2[:, 1] = anchor_y + (q[:, 1] - anchor_y) * sy
        q2[:, 2] = q[:, 2] * sz
        return q2

    sx, sy = length_2d / length_3d, width_2d / width_3d
    for _ in range(6):
        q2 = apply(sx, sy, 1.0)
        length_now, _ = a4_heel_length(q2 @ rot.T, heel_x)
        width_now = pca_measure(q2)['width_mm']
        sx *= length_2d / length_now
        sy *= width_2d / width_now
    sz = 1.0 if height_scale == 'none' else math.sqrt(sx * sy)
    q2 = apply(sx, sy, sz)
    p2 = q2 @ rot.T
    after_pca = pca_measure(q2)
    length_after, toe_after = a4_heel_length(p2, heel_x)

    cloud.points = o3d.utility.Vector3dVector(p2)
    out_ply = run_dir / 'foot_calibrated_to_2d_mm.ply'
    o3d.io.write_point_cloud(str(out_ply), cloud)

    calib = dict(
        mode='a4',
        frame='3D length: A4 heel edge to toe along A4 X; width/height: PCA frame; 2D: A4',
        length_2d_mm=length_2d, width_2d_mm=width_2d,
        length_3d_mm=round(length_3d, 1), width_3d_mm=width_3d,
        height_3d_before_mm=pca_before['midfoot_dorsum_height_mm'],
        heel_edge=m.get('heel_edge'), heel_reference_x_mm=heel_x,
        toe_x_before_mm=round(toe_before, 2), toe_x_after_mm=round(toe_after, 2),
        pca_span_length_before_mm=pca_before['length_mm'],
        scale_length_x=round(sx, 5), scale_width_y=round(sy, 5), scale_height_z=round(sz, 5),
        height_scale_mode=height_scale,
        scale_anchor='length: A4 heel edge; width: PCA footprint center',
        after_calibration=dict(length_mm=round(length_after, 1), width_mm=after_pca['width_mm'],
                               midfoot_dorsum_height_mm=after_pca['midfoot_dorsum_height_mm']),
        final=dict(length_mm=length_2d, width_mm=width_2d,
                   instep_height_mm=after_pca['midfoot_dorsum_height_mm']),
        definitions={'length': 'A4 X distance from A4 heel edge to most anterior foot point, no trimming',
                     'width': pca_before['definitions']['width'],
                     'height': pca_before['definitions']['height']},
        calibrated_ply=str(out_ply.resolve()),
        note='뒤꿈치를 A4 짧은 변 끝에 맞춰 찍은 것으로 가정. 뒤꿈치 접촉은 코드로 확인하지 않음.')
    warn = None
    if not (0.8 <= sx <= 1.25 and 0.8 <= sy <= 1.25):
        warn = (f'경고: 보정 배율이 큽니다 (길이 {sx:.3f}, 폭 {sy:.3f}). '
                '2D/3D 중 한쪽의 발 분리, A4 배율, 뒤꿈치 위치를 확인하세요.')
        calib['warning'] = warn
    (run_dir / 'calibration_to_2d.json').write_text(
        json.dumps(calib, ensure_ascii=False, indent=2), encoding='utf-8')
    return calib, warn


def calibrate_3d_to_2d(result_3d, length_2d, width_2d, height_scale='mean'):
    """3D 발 점군을 2D 길이/폭에 맞춤. 3D 치수는 PCA 측정 좌표계만 사용.

    - auto_foot_a4.foot_measurement_frame()으로 PCA 좌표(q = p @ rot)를 만듭니다.
    - 3D 길이/폭 = pca_measure(q): PCA 길이축 최소~최대 범위(발끝·뒤꿈치 절사 없음), 5mm 구간 최대 폭.
    - PCA 길이축 x sx, PCA 폭축 x sy, Z x sz (발 범위 중앙 기준).
      주축 방향으로만 늘리므로 보정 후에도 PCA 축 방향은 그대로입니다.
    - 보정 점군을 같은 PCA 좌표에서 pca_measure()로 다시 재서 발등 높이를 얻습니다.
    """
    m = result_3d['measurements']
    run_dir = result_3d['run_dir']
    if m is None or m.get('status') != 'UNVALIDATED_ESTIMATE':
        reason = (m or {}).get('reason', '3D 측정 결과 없음')
        return None, f'3D 측정 실패로 보정하지 않음: {reason}'
    ply = run_dir / 'foot_candidate_mm.ply'
    if not ply.is_file():
        return None, '3D 발 후보 점군(foot_candidate_mm.ply)이 없어 보정하지 않음'
    import open3d as o3d
    import auto_foot_a4

    cloud = o3d.io.read_point_cloud(str(ply))
    p = np.asarray(cloud.points).copy()                  # 저장 좌표 (A4, 표시용)
    q, rot = auto_foot_a4.foot_measurement_frame(p)      # PCA 측정 좌표

    before = pca_measure(q)
    length_3d, width_3d = before['length_mm'], before['width_mm']

    sx = length_2d / length_3d                           # PCA 길이축 배율
    sy = width_2d / width_3d                             # PCA 폭축 배율
    sz = 1.0 if height_scale == 'none' else math.sqrt(sx * sy)

    cx, cy = (q[:, :2].min(0) + q[:, :2].max(0)) / 2     # 발 범위 중앙 (PCA, 절사 없음)
    q2 = q.copy()
    q2[:, 0] = cx + (q[:, 0] - cx) * sx
    q2[:, 1] = cy + (q[:, 1] - cy) * sy
    q2[:, 2] = q[:, 2] * sz                              # Z=0 은 바닥(A4) 평면

    after = pca_measure(q2)

    # 저장은 auto_foot_a4 와 같이 A4 표시 좌표로 되돌림 (rot 는 직교행렬)
    cloud.points = o3d.utility.Vector3dVector(q2 @ rot.T)
    out_ply = run_dir / 'foot_calibrated_to_2d_mm.ply'
    o3d.io.write_point_cloud(str(out_ply), cloud)

    calib = dict(
        mode='pca',
        frame='3D: PCA measurement frame only (auto_foot_a4.foot_measurement_frame); 2D: A4',
        length_2d_mm=length_2d, width_2d_mm=width_2d,
        length_3d_mm=length_3d, width_3d_mm=width_3d,
        height_3d_before_mm=before['midfoot_dorsum_height_mm'],
        scale_length_x=round(sx, 5), scale_width_y=round(sy, 5), scale_height_z=round(sz, 5),
        height_scale_mode=height_scale,
        scale_anchor='PCA footprint center',
        after_calibration=dict(length_mm=after['length_mm'], width_mm=after['width_mm'],
                               midfoot_dorsum_height_mm=after['midfoot_dorsum_height_mm']),
        final=dict(length_mm=length_2d, width_mm=width_2d,
                   instep_height_mm=after['midfoot_dorsum_height_mm']),
        definitions=before['definitions'],
        calibrated_ply=str(out_ply.resolve()),
        note='길이/폭 최종값은 2D(A4). 3D는 PCA 좌표에서 재고 PCA 축으로 배율 보정, 높이는 보정 점군에서 재계산.')
    warn = None
    if not (0.8 <= sx <= 1.25 and 0.8 <= sy <= 1.25):
        warn = (f'경고: 보정 배율이 큽니다 (길이 {sx:.3f}, 폭 {sy:.3f}). '
                '2D/3D 중 한쪽의 발 분리 또는 A4 배율을 확인하세요.')
        calib['warning'] = warn
    (run_dir / 'calibration_to_2d.json').write_text(
        json.dumps(calib, ensure_ascii=False, indent=2), encoding='utf-8')
    return calib, warn


# ---------------------------------------------------------------------
# 4단계: 추천 (shoe_recommender.py)
# ---------------------------------------------------------------------
def run_recommend(profile, args, out, mode):
    import shoe_recommender as sr

    title = 'PCA 방식' if mode == 'pca' else 'A4 뒤꿈치 기준 방식'
    print(f'\n========== [4/4] 신발 추천 (shoe_recommender, {title}) ==========', flush=True)
    report = sr.recommend_shoes(profile, target_situation=args.situation)
    rec_dir = out / f'4_recommend_{mode}'
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / 'recommendation.json').write_text(
        json.dumps(dict(foot_profile=profile, report=report), ensure_ascii=False, indent=2),
        encoding='utf-8')

    s = report['summary']
    print(f"• 맨발 계측 : 길이 {s['length_mm']}mm | 발볼 {s['width_mm']}mm | "
          f"발등높이 {s['instep_height_mm']}mm | 아치 '{s['arch_type']}'")
    print(f"• 착화 보정 : {s['sock_label']} -> 유효 발볼 {s['effective_width_mm']}mm | "
          f"기본 사이즈 {s['base_size_mm']}mm")
    print(f"• 체형 진단 : {s['foot_width_type']}")
    for sit_key, slots in report['recommendations'].items():
        print(f"\n■ {sr.SITUATION_LABELS[sit_key]}")
        for item in slots:
            print(f"  [{item['slot_role']}] (ID {item['id']}) {item['brand']} - {item['model']}")
            print(f"      ▶ 권장 사이즈 {item['recommended_size_mm']} mm ({item['offset_summary']}) "
                  f"| 적합도 {item['match_score']}점 | {item['price_krw']:,}원")

    if not args.no_show:
        first = args.situation if args.situation != 'all' else 'daily'
        sr.show_visual_recommendation_cards(report, situation_key=first)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description='2D -> 3D -> 추천 통합 실행')
    # 2D (FootFrame): 좌측 2장, 우측 2장, 상단 2장
    ap.add_argument('--left', nargs='+', type=Path, help='좌측 사진 2장 (기본: samples/side 앞 2장)')
    ap.add_argument('--right', nargs='+', type=Path, help='우측 사진 2장 (기본: samples/side 뒤 2장)')
    ap.add_argument('--top', nargs='+', type=Path, help='상단 사진 2장 (기본: samples/top 앞 2장)')
    ap.add_argument('--weights', type=Path, help='YOLO 아치 모델 (기본: models/arch_best.pt)')
    ap.add_argument('--no-arch', action='store_true', help='YOLO 아치 분류 제외')
    ap.add_argument('--validate', action='store_true', help='FootFrame 정밀 오차 검사')
    # 3D 입력: 영상(기본) 또는 이미 만든 dense / A4 정렬 점군
    ap.add_argument('--video', type=Path, default=None, help='발 주위를 돌며 찍은 영상 (초당 --fps 장 추출)')
    ap.add_argument('--fps', type=float, default=5.0, help='영상에서 초당 추출할 장수 (기본 5)')
    ap.add_argument('--colmap-python', default=sys.executable,
                    help='video_to_dense.py 를 실행할 Python (CUDA pycolmap 이 설치된 환경)')
    ap.add_argument('--dense', default=None, help='이미 만든 COLMAP dense/0 폴더')
    ap.add_argument('--aligned', default=None, help='기존 scene_a4_mm.ply (COLMAP/A4 단계 생략)')
    # 3D 길이 방식, 보정
    ap.add_argument('--length-mode', choices=['both', 'pca', 'a4'], default='both',
                    help='both(기본): 두 방식 모두 / pca: PCA 점 범위 / a4: A4 뒤꿈치 변~발끝')
    ap.add_argument('--height-scale', choices=['none', 'mean'], default='mean',
                    help="mean(기본): Z에 sqrt(길이배율*폭배율) 적용 / none: 높이(Z) 그대로")
    # 추천
    ap.add_argument('--sock', choices=['thin', 'normal', 'thick'], default='normal')
    ap.add_argument('--situation', default='all',
                    choices=['all', 'daily', 'running', 'training', 'outdoor', 'classic'])
    # 공통
    ap.add_argument('--output', type=Path, default=ROOT / 'integrated_results')
    ap.add_argument('--no-show', action='store_true', help='창을 열지 않고 파일만 저장')
    args = ap.parse_args(argv)

    # 2D 사진: 좌측 2장 + 우측 2장 + 상단 2장 (지정하지 않으면 samples 사용)
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    sample = lambda d: sorted(p for p in (ROOT / 'samples' / d).iterdir() if p.suffix.lower() in exts)
    if args.left is None and args.right is None:
        side = sample('side')
        args.left, args.right = side[:2], side[2:4]
    if args.top is None:
        args.top = sample('top')[:2]
    for name in ('left', 'right', 'top'):
        if len(getattr(args, name) or []) != 2:
            ap.error(f'--{name} 사진은 정확히 2장이어야 합니다 (좌측 2 + 우측 2 + 상단 2).')

    if args.no_show:
        import matplotlib
        matplotlib.use('Agg')
    if not (args.video or args.dense or args.aligned):
        import auto_foot_a4
        args.dense = auto_foot_a4.DEFAULT

    out = args.output / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    modes = ['pca', 'a4'] if args.length_mode == 'both' else [args.length_mode]
    summary = dict(output=str(out.resolve()), length_modes=modes,
                   photos=dict(left=[str(p) for p in args.left], right=[str(p) for p in args.right],
                               top=[str(p) for p in args.top]))

    def save():
        (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                          encoding='utf-8')

    # 1. 2D
    r2 = run_2d(args, out)
    summary['2d'] = r2
    if r2['length_mm'] is None or r2['width_mm'] is None:
        summary['status'] = 'FAILED_2D'
        save()
        print('\n2D 길이/폭이 확정되지 않아(ON HOLD) 3D 보정과 추천을 진행하지 않습니다.'
              f"\n2D 결과: {r2['results_json']}")
        return 1
    L2, W2 = float(r2['length_mm']), float(r2['width_mm'])
    print(f'\n→ 2D 결과: 길이 {L2:.2f} mm / 폭 {W2:.2f} mm / 아치 {r2["arch_label"] or r2["arch_status"]}')

    # 0. 영상 -> dense
    dense, aligned, input_error = args.dense, args.aligned, None
    if args.video:
        dense, input_error = run_video(args, out)
        summary['video'] = dict(path=str(args.video), fps=args.fps,
                                dense=str(dense) if dense else None, error=input_error)
        if input_error:
            print(input_error)

    summary['modes'] = {}
    for mode in modes:
        result = summary['modes'][mode] = {}
        # 2. 3D (두 번째 방식은 첫 방식이 만든 A4 정렬 점군을 재사용해 같은 정렬·배율을 씀)
        r3 = None
        if not input_error:
            r3 = run_3d(args, out, mode, dense=dense, aligned=aligned)
            result['3d'] = dict(exit_code=r3['exit_code'],
                                run_dir=str(r3['run_dir']) if r3['run_dir'] else None,
                                measurements=r3['measurements'])
            scene = r3['run_dir'] / 'scene_a4_mm.ply' if r3['run_dir'] else None
            if not aligned and scene is not None and scene.is_file():
                aligned = scene

        # 3. 2D 기준 3D 보정
        title = 'PCA 방식' if mode == 'pca' else 'A4 뒤꿈치 기준 방식'
        print(f'\n========== [3/4] 3D를 2D 길이/폭에 맞춰 보정 ({title}) ==========', flush=True)
        if r3 is None or r3['run_dir'] is None:
            calib, msg = None, input_error or '3D 단계 실패'
        elif mode == 'a4':
            calib, msg = calibrate_3d_to_2d_a4(r3, L2, W2, args.height_scale)
        else:
            calib, msg = calibrate_3d_to_2d(r3, L2, W2, args.height_scale)
        result['calibration'] = calib
        instep = None
        if calib is not None:
            instep = calib['final']['instep_height_mm']
            print(f"3D 원래값 : 길이 {calib['length_3d_mm']} / 폭 {calib['width_3d_mm']} / "
                  f"높이 {calib['height_3d_before_mm']} mm")
            print(f"보정 배율 : 길이 x{calib['scale_length_x']} / 폭 x{calib['scale_width_y']} / "
                  f"높이 x{calib['scale_height_z']}")
            print(f"보정 후   : 길이 {calib['after_calibration']['length_mm']} / "
                  f"폭 {calib['after_calibration']['width_mm']} / 발등 높이 {instep} mm")
            if msg:
                print(msg)
        else:
            print(msg + '\n→ 발등 높이 없이 2D 길이/폭과 아치만으로 추천합니다.')
            result['calibration_skipped_reason'] = msg

        # 4. 추천
        profile = dict(length_mm=L2, width_mm=W2, arch_type=r2['arch_label'],
                       instep_height_mm=instep, sock_type=args.sock)
        result['foot_profile'] = profile
        run_recommend(profile, args, out, mode)
        result['status'] = 'OK' if calib is not None else 'OK_2D_ONLY'
        save()

    summary['status'] = 'OK' if all(r['status'] == 'OK' for r in summary['modes'].values()) else \
        ('PARTIAL' if any(r['status'] == 'OK' for r in summary['modes'].values()) else 'OK_2D_ONLY')
    save()
    print(f'\n통합 결과 폴더: {out.resolve()}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
