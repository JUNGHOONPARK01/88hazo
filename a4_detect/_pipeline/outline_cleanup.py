#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3D 발 후보 점군에서 2D 위 사진 발 윤곽 밖의 점(A4 종이 위 잡음 등)을 지웁니다.

FootFusion 의 outline_cleanup.select() 를 그대로 옮겼습니다.
  - 입력 윤곽: FootFrame.py 가 위 사진 2장마다 저장하는 top-N_a4_mask.png
               (A4 평면, 1 px = 1 mm, 크기 210 x 297, x = 뒤꿈치 쪽 짧은 변에서의 거리)
  - 두 윤곽을 합치고 MARGIN_MM 만큼 넓힌 뒤, 그 밖에 떨어지는 3D 점을 지웁니다. 점을 늘리거나 옮기지는 않습니다.
  - 3D A4 좌표(오른손, Z 위)에서 뒤꿈치 변(xmin/xmax)을 알아야 2D 윤곽과 방향을 맞출 수 있습니다.
  - 안전장치: 두 윤곽이 서로 다르거나(IoU < 0.65), 점이 너무 많이 지워지거나(65% 미만 남음),
    발등 높이(30 mm 위) 점이 5% 넘게 지워지면 정리하지 않고 원래 점군을 그대로 씁니다.
"""
import cv2 as cv
import numpy as np

# 2D 윤곽을 이만큼 넓힌 뒤 바깥 점을 지움. 위 사진 두 장의 윤곽 차이(세트 1: 95%가 2.9 mm 이내)와
# 2D/3D A4 정렬 오차를 덮는 크기이며 auto_foot_a4 의 4 mm 발자국 확장과 같습니다.
MARGIN_MM = 4
# 정리 후 발끝(뒤꿈치->발끝 방향 99 백분위)이 이보다 많이 바뀌면 경고를 남깁니다.
TOE_WARNING_MM = 2.0


def select(points, masks, edge):
    """points: 3D A4 좌표(mm) 발 후보 점, masks: 위 사진 윤곽 2장, edge: 3D 뒤꿈치 변 'xmin'/'xmax'.

    돌려줌: (keep, info). 정리하지 못하면 keep 은 None 이고 info['status'] == 'SKIPPED'.
    """
    if edge not in ('xmin', 'xmax'):
        return None, dict(status='SKIPPED', reason='verified_heel_edge_unavailable')
    if len(masks) != 2:
        return None, dict(status='SKIPPED', reason='two_qualified_top_masks_required', views=len(masks))
    a, b = [np.asarray(m) > 0 for m in masks]
    if a.shape != (210, 297) or b.shape != a.shape:
        return None, dict(status='SKIPPED', reason='invalid_mask_shape')
    union = a | b
    total = int(union.sum())
    iou = float((a & b).sum() / max(1, total))
    if not total or iou < .65:
        return None, dict(status='SKIPPED', reason='top_masks_disagree', mask_iou=iou)
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*MARGIN_MM+1, 2*MARGIN_MM+1))
    reach = cv.dilate(np.uint8(union), disk) > 0
    # 뒤꿈치가 xmax 쪽이면 Z축으로 180도 돌린 것과 같음 (x -> -x, y -> -y)
    d = 1 if edge == 'xmin' else -1
    x = np.rint((d*points[:, 0]+148.5)*296/297).astype(int)
    y = np.rint((d*points[:, 1]+105)*209/210).astype(int)
    valid = (x >= 0) & (x < 297) & (y >= 0) & (y < 210)
    keep = np.zeros(len(points), bool)
    keep[valid] = reach[y[valid], x[valid]]
    n = int(keep.sum())
    core = points[:, 2] > 30
    core_retained = float(keep[core].mean()) if core.any() else None
    info = dict(method='two_top_mask_union_a4_plane', mask_iou=round(iou, 4), margin_mm=MARGIN_MM,
                input_points=len(points), kept_points=n, removed_points=len(points)-n,
                core_retained=round(core_retained, 4) if core_retained is not None else None)
    if n < max(1000, .65*len(points)) or (core_retained is not None and core_retained < .95):
        return None, dict(info, status='SKIPPED', reason='excessive_candidate_or_high_surface_loss')
    toe_shift = float(np.percentile(d*points[:, 0], 99)-np.percentile(d*points[keep, 0], 99))
    info['toe_shift_mm'] = round(toe_shift, 2)
    warnings = []
    if abs(toe_shift) > TOE_WARNING_MM:
        warnings.append(f'toe_end_changed_over_{TOE_WARNING_MM:g}_mm')
    # 점검용: 윤곽을 좌우로 뒤집었을 때 남는 점 수. 정상이면 원래 방향이 더 많이 남습니다.
    ym = 209 - y
    mirrored = np.zeros(len(points), bool)
    mirrored[valid] = reach[ym[valid], x[valid]]
    info['kept_points_if_mirrored'] = int(mirrored.sum())
    if mirrored.sum() > 1.02 * n:
        warnings.append('outline_may_be_mirrored')
    if warnings:
        info['warning'] = ', '.join(warnings)
    return keep, dict(info, status='APPLIED')
