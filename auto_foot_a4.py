#!/usr/bin/env python3
"""Experimental A4 alignment and foot estimates. No trained foot model required.
Uses the UNDISTORTED dense images AND their matching sparse camera model.
Display/saved coordinates: A4 long edge X, short edge Y, up Z.
Width and candidate-midfoot height use an internal PCA frame.
Default length assumes heel touches an A4 short edge and foot parallels A4 X.
Use --length-reference observed for the previous unanchored measurement.
Does not certify anatomy, scale accuracy, or shoe fit. See README_KO.md.
"""
import argparse
from pathlib import Path
import json
import subprocess
import sys
from datetime import datetime
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT = 'dense/0'


def read_model(folder):
    cameras = {}
    for line in (folder / 'cameras.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        s = line.split()
        ident, model, w, h = int(s[0]), s[1], int(s[2]), int(s[3])
        p = list(map(float, s[4:]))
        if model == 'PINHOLE':
            fx, fy, cx, cy = p
        elif model == 'SIMPLE_PINHOLE':
            fx, cx, cy = p
            fy = fx
        else:
            raise ValueError('왜곡 보정된 dense/sparse 모델이 필요합니다. 지원하지 않는 모델: ' + model)
        cameras[ident] = (np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), w, h)
    lines = (folder / 'images.txt').read_text().splitlines()
    views, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith('#'):
            continue
        s = line.split(maxsplit=9)
        if len(s) != 10:
            raise ValueError('images.txt 형식이 올바르지 않습니다.')
        q = np.array(list(map(float, s[1:5])))  # COLMAP qw qx qy qz
        R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        t = np.array(list(map(float, s[5:8])))
        K, w, h = cameras[int(s[8])]
        views.append(dict(name=s[9], R=R, C=-R.T @ t, K=K, w=w, h=h))
        i += 1  # points2D line, which can legitimately be empty
    return views


def plane_intersections(pixels, view, n, d):
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(view['K']).T @ view['R']
    den = rays @ n
    if np.min(np.abs(den)) < 1e-8:
        return None
    depth = -(view['C'] @ n + d) / den
    if np.any(depth <= 0):
        return None
    return view['C'] + depth[:, None] * rays


def rectangle_candidate(points, normal):
    e = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(e, axis=1)
    if np.min(lengths) < 1e-8:
        return None
    unit = e / lengths[:, None]
    if np.max(np.abs(np.sum(unit * np.roll(unit, -1, axis=0), axis=1))) > .13:
        return None
    if max(abs(lengths[0]/lengths[2]-1), abs(lengths[1]/lengths[3]-1)) > .12:
        return None
    sides = np.array([(lengths[0]+lengths[2])/2, (lengths[1]+lengths[3])/2])
    k = int(np.argmax(sides))
    long, short = sides[k], sides[1-k]
    if abs(long/short/(297/210)-1) > .08:
        return None
    return dict(center=points.mean(0), x=unit[k], n=normal,
                scale=float((297/long+210/short)/2), short=float(short))


def find_quads(image):
    import cv2
    h, w = image.shape[:2]
    factor = min(1., 1400/max(h, w))
    small = cv2.resize(image, None, fx=factor, fy=factor)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    masks = [cv2.inRange(hsv, (0, 0, 115), (179, 95, 255)),
         cv2.inRange(hsv, (0, 0, 215), (179, 30, 255)),
         cv2.inRange(hsv, (0, 0, 200), (179, 40, 255)),
         cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)]
    quads = []
    for mask in masks:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:60]:
            hull = cv2.convexHull(contour)
            area = cv2.contourArea(hull)
            if not .015*small.shape[0]*small.shape[1] < area < .9*small.shape[0]*small.shape[1]:
                continue
            for eps in [.015, .025, .04]:
                poly = cv2.approxPolyDP(hull, eps*cv2.arcLength(hull, True), True)
                if len(poly) != 4 or not cv2.isContourConvex(poly):
                    continue
                p = poly[:, 0].astype(float)
                if np.any(p[:, 0] < 3) or np.any(p[:, 0] > small.shape[1]-4) or np.any(p[:, 1] < 3) or np.any(p[:, 1] > small.shape[0]-4):
                    continue
                p /= factor
                if not any(np.linalg.norm(p.mean(0)-q.mean(0)) < 8 and abs(cv2.contourArea(p.astype(np.float32))/cv2.contourArea(q.astype(np.float32))-1) < .05 for q in quads):
                    quads.append(p)
                break
    return quads


def consensus(candidates, views):
    best = []
    for a in candidates:
        selected = {}
        for b in candidates:
            if (np.linalg.norm(a['center']-b['center']) < .09*a['short']
                    and abs(b['scale']/a['scale']-1) < .08
                    and abs(a['x'] @ b['x']) > .98):
                selected.setdefault(b['view'], b)
        group = list(selected.values())
        if len(group) > len(best):
            best = group
    if len(best) < 3:
        raise ValueError('A4를 서로 다른 3장 이상에서 일관되게 찾지 못했습니다. detection 폴더를 확인하세요.')
    centers = np.array([views[b['view']]['C'] for b in best])
    baseline = np.max(np.linalg.norm(centers[:, None]-centers[None, :], axis=2))
    if baseline < .3*best[0]['short']:
        raise ValueError('A4 검출 사진들의 촬영 위치 차이가 부족합니다.')
    center = np.median([b['center'] for b in best], axis=0)
    scale = float(np.median([b['scale'] for b in best]))
    axes = np.array([b['x'] if b['x'] @ best[0]['x'] > 0 else -b['x'] for b in best])
    x = axes.mean(0)
    x /= np.linalg.norm(x)
    n = best[0]['n']
    y = np.cross(n, x)
    y /= np.linalg.norm(y)
    x = np.cross(y, n)
    return center, np.column_stack([x, y, n]), scale, best


def measure(points, skip_length_check=False):
    # Lower-foot candidate only. PCA sign is deliberately NOT claimed as toe direction.
    lo, hi = np.percentile(points[:, :2], [1, 99], axis=0)
    length = float(hi[0]-lo[0])
    bins = np.arange(lo[0], hi[0], 5.)
    widths = []
    for a in bins:
        section = points[(points[:, 0] >= a) & (points[:, 0] < a+5)]
        if len(section) >= 20:
            widths.append(float(np.diff(np.percentile(section[:, 1], [1, 99]))[0]))
    mid = (lo[0]+hi[0])/2
    section = points[np.abs(points[:, 0]-mid) < 4]
    height = float(np.percentile(section[:, 2], 95)) if len(section) >= 30 else None
    if (not skip_length_check and not 120 < length < 380) or not widths or not 40 < max(widths) < 180:
        raise ValueError('발 크기/분리가 불안정합니다. 정렬 점군은 저장하지만 치수는 출력하지 않습니다.')
    return dict(length_mm=round(length, 1), width_mm=round(max(widths), 1),
                midfoot_dorsum_height_mm=round(height, 1) if height is not None else None,
                status='UNVALIDATED_ESTIMATE',
                definitions={'length':'1-99 percentile longitudinal span of footprint-selected points, 2..100 mm above local floor',
                             'width':'maximum 1-99 percentile width in 5 mm longitudinal bins',
                             'height':'95th percentile Z within +/-4 mm of mid-length; not plantar arch height'})


def foot_measurement_frame(points):
    """Return an independent measurement copy. Preserve display A4 coordinates."""
    values, vectors = np.linalg.eigh(np.cov(points[:, :2].T))
    if values[-1] / max(values[0], 1e-8) < 1.5:
        raise ValueError('발 길이 방향이 불확실합니다.')
    x = vectors[:, -1]
    if x[0] < 0:
        x = -x
    rot = np.eye(3)
    rot[:2, :2] = np.column_stack([x, [-x[1], x[0]]])
    return points @ rot, rot


# 다리 점(110~180 mm 높이)이 발 중앙의 한쪽에 이 비율 이상 있으면 그쪽을 뒤꿈치로 봄.
LEG_SIDE_SHARE = 0.90


def heel_side_from_leg(points, scene_points):
    """발목 위 다리 점이 발 중앙의 어느 쪽에 모여 있는지로 뒤꿈치 쪽 A4 짧은 변(xmin/xmax)을 정함.

    다리는 뒤꿈치 위에 서 있으므로 다리 점 대부분이 발의 뒤꿈치 쪽 절반에 있습니다.
    예전 규칙(다리 점 중앙값이 발 중앙에서 발 길이의 20% 이상 떨어져야 함)은 정강이가 앞으로 기울거나
    발이 크면 정상 자세에서도 실패했습니다 (세트 1: 52.4 mm < 54.4 mm). 방향(어느 쪽 절반)만 봅니다.
    """
    lo, hi = np.percentile(points[:,:2], [1,99], axis=0)
    region = ((scene_points[:,2] > 110) & (scene_points[:,2] < 180)
              & (scene_points[:,0] > lo[0]-30) & (scene_points[:,0] < hi[0]+30)
              & (scene_points[:,1] > lo[1]-20) & (scene_points[:,1] < hi[1]+20))
    leg = scene_points[region]
    if len(leg) < 100:
        raise ValueError('뒤꿈치 쪽을 자동 판별할 다리 점이 부족합니다. 발목 위쪽까지 촬영하거나 --heel-edge xmin/xmax를 지정하세요.')
    center_x = (lo[0]+hi[0])/2
    share_xmax = float(np.mean(leg[:,0] > center_x))
    if share_xmax >= LEG_SIDE_SHARE:
        edge = 'xmax'
    elif share_xmax <= 1-LEG_SIDE_SHARE:
        edge = 'xmin'
    else:
        raise ValueError(f'다리 점이 발 중앙 양쪽에 섞여 있어(한쪽 {max(share_xmax, 1-share_xmax):.0%}) 뒤꿈치 쪽을 '
                         '판별하지 못했습니다. --heel-edge xmin/xmax로 지정할 수 있습니다.')
    return edge, dict(direction_method=f'share of lower-leg points (110..180 mm high) on one half of the foot >= {LEG_SIDE_SHARE:.0%}',
                      lower_leg_points=len(leg), lower_leg_median_x_mm=round(float(np.median(leg[:,0])),2),
                      lower_leg_share_on_heel_side=round(max(share_xmax, 1-share_xmax),4))


def heel_edge_length(points, scene_points, heel_edge='auto'):
    """Length along A4 X from an ASSUMED heel contact edge to observed toe.
    Heel contact cannot be verified from missing heel geometry. The user must
    arrange the foot so its posterior heel extremity touches a short A4 edge.
    """
    _, rot = foot_measurement_frame(points)
    angle = float(np.degrees(np.arccos(np.clip(abs(rot[0,0]), 0, 1))))
    if angle > 15:
        raise ValueError(f'발과 A4 긴 변의 방향 차이가 약 {angle:.1f}도입니다. 발을 나란히 놓고 촬영하세요.')
    edge = heel_edge
    details = dict(requested_edge=heel_edge, foot_axis_angle_deg=round(angle,2),
                   heel_contact_assumed=True, heel_contact_verified=False,
                   reference='A4 short edge; user-supplied placement constraint')
    if edge == 'auto':
        edge, leg_details = heel_side_from_leg(points, scene_points)
        details.update(leg_details)
    else:
        details['direction_method'] = 'explicit user edge'
    heel_x = -148.5 if edge == 'xmin' else 148.5
    # Preserve the existing 1/99 percentile noise trimming at the TOE end only.
    toe_percentile = 99 if edge == 'xmin' else 1
    toe_x = float(np.percentile(points[:,0], toe_percentile))
    length = toe_x-heel_x if edge == 'xmin' else heel_x-toe_x
    if not 120 < length < 380:
        raise ValueError(f'A4 끝 기준 길이 {length:.1f}mm가 검사 범위 밖입니다. 발 분리·뒤꿈치 방향·배율을 확인하세요.')
    if abs(toe_x) > 180:
        raise ValueError('발가락 끝이 처리 영역 경계에 가까워 잘림 여부를 확인해야 합니다.')
    details.update(heel_edge=edge, heel_reference_x_mm=heel_x,
                   toe_x_mm=toe_x, toe_percentile=toe_percentile,
                   length_mm=round(float(length),1),
                   length_definition='A4-X distance from assumed heel edge to trimmed observed toe extent')
    return details


def plot_result(points, colors, board, result, out, show):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    ids = rng.choice(len(points), min(len(points), 30000), replace=False)
    p, c = points[ids], colors[ids]
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(231, projection='3d')
    ax.scatter(*p.T, c=c, s=.4)
    ax.plot(*board.T, color='red')
    ax.set(xlabel='X mm', ylabel='Y mm', zlabel='Z mm', title='A4 axes: X=297, Y=210, Z=up')
    if result.get('heel_reference_x_mm') is not None:
        hx, tx = result['heel_reference_x_mm'], result['toe_x_mm']
        ax.plot([hx,hx],[-105,105],[0,0], color='blue', linewidth=2)
        ax.plot([hx,tx],[-85,-85],[0,0], color='green', linewidth=2)
    ax.tick_params(labelsize=8)
    ax.set_box_aspect([max(np.ptp(points[:, 0]), 1), max(np.ptp(points[:, 1]), 1), max(np.ptp(points[:, 2]), 1)])
    end_title = 'A4 end view: Y-Z'
    specifications = [(232, 0, 1, 'Top: X-Y', False), (233, 1, 2, end_title, False),
                      (234, 0, 2, 'Side +Y: X-Z', False), (235, 0, 2, 'Side -Y: X-Z', True)]
    for num, a, b, title, reverse in specifications:
        ax = fig.add_subplot(num)
        # Near points are painted last to give opposing side views.
        depth_axis = ({0, 1, 2}-{a, b}).pop()
        order = np.argsort(p[:, depth_axis])
        if reverse:
            order = order[::-1]
        ax.scatter(p[order, a], p[order, b], c=c[order], s=.6)
        ax.plot(board[:, a], board[:, b], 'r-', linewidth=1)
        ax.set(title=title, xlabel='XYZ'[a]+' (mm)', ylabel='XYZ'[b]+' (mm)')
        if a == 0 and result.get('heel_reference_x_mm') is not None:
            hx, tx = result['heel_reference_x_mm'], result['toe_x_mm']
            ax.axvline(hx, color='blue', linestyle='--', linewidth=1.5, label='Assumed heel edge')
            ax.axvline(tx, color='green', linestyle='--', linewidth=1.5, label='Observed toe')
            if b == 1:
                ax.annotate('', xy=(tx,-85), xytext=(hx,-85), arrowprops=dict(arrowstyle='<->', color='green'))
                ax.text((hx+tx)/2,-80, f"{result['length_mm']:.1f} mm", ha='center', color='green', fontsize=9)
                ax.legend(fontsize=7,loc='upper right')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.2)
        if reverse:
            ax.invert_xaxis()
    ax = fig.add_subplot(236)
    ax.axis('off')
    def value(key):
        v = result.get(key)
        return 'Unavailable' if v is None else f'{v:.1f} mm'
    status = result.get('status', 'UNKNOWN')
    text = (f"{status}\n\n"
            f"Foot length: {value('length_mm')}\n"
            f"Foot width: {value('width_mm')}\n"
            f"Midfoot dorsum: {value('midfoot_dorsum_height_mm')}\n\n"
            "Display: A4 frame (mm)\n"
            "X: long edge / Y: short edge\n"
            "Z: above floor / origin: A4 center\n\n"
            f"Length reference: {result.get('length_reference', 'unknown')}\n"
            "Blue: assumed heel / green: observed toe\n"
            "Width/height: internal candidate PCA frame.\n"
            "No anatomical front/left/right identification.\n"
            "If failed: see failure.json / terminal.")
    ax.text(.02, .95, text, va='top', fontsize=10)
    fig.tight_layout(pad=2.0, w_pad=3.0)
    fig.savefig(out/'result.png', dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def segment_foot_from_floor(cloud):
    """Seed a 2D footprint with elevated points; recover nearby low surface points.
    This is an experimental geometric mask, not semantic foot segmentation.
    No points are synthesized and no skin/sock color rules are used.
    """
    from scipy import ndimage as ndi
    import open3d as o3d
    all_points = np.asarray(cloud.points)
    roi = (np.abs(all_points[:,0]) < 190) & (np.abs(all_points[:,1]) < 140)
    original_indices = np.flatnonzero(roi)
    p = all_points[roi]
    ring = ((np.abs(p[:,0]) > 155) | (np.abs(p[:,1]) > 112)) & (np.abs(p[:,2]) < 15)
    if np.count_nonzero(ring) < 500:
        raise ValueError('A4 주변 바닥 점이 부족해 바닥 잡음 수준을 추정할 수 없습니다.')
    A = np.c_[p[:,:2], np.ones(len(p))]
    use = ring.copy()
    for _ in range(4):
        if use.sum() < 100:
            raise ValueError('바닥 평면을 안정적으로 추정하지 못했습니다.')
        coef = np.linalg.lstsq(A[use], p[use,2], rcond=None)[0]
        h = p[:,2] - A @ coef
        median = np.median(h[use])
        sigma = 1.4826*np.median(np.abs(h[use]-median))
        use = ring & (np.abs(h-median) < max(2.5*sigma, 2.))
    seed_height = max(10., float(np.percentile(h[ring],99))+3.)
    if seed_height > 20:
        raise ValueError('바닥 변형 또는 잡음이 커서 발과 바닥을 구별하기 어렵습니다.')
    step = 2.
    origin = np.array([-190., -140.])
    shape = (191,141)
    ij = np.floor((p[:,:2]-origin)/step).astype(int)
    seed = (h > seed_height) & (h < 85.)
    grid = np.zeros(shape, dtype=np.int32)
    np.add.at(grid, (ij[seed,0], ij[seed,1]), 1)
    occupancy = ndi.binary_closing(grid >= 2, iterations=2)
    labels, _ = ndi.label(occupancy)
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    chosen = int(np.argmax(sizes))
    if sizes[chosen] < 100:
        raise ValueError('바닥 위에서 충분한 크기의 발 후보 영역을 찾지 못했습니다.')
    if len(sizes) > 2 and np.partition(sizes,-2)[-2] > .4*sizes[chosen]:
        raise ValueError('바닥 위에 큰 영역이 여러 개 있어 발을 결정할 수 없습니다.')
    footprint = ndi.binary_fill_holes(labels == chosen)
    footprint = ndi.binary_dilation(footprint, iterations=2)  # 4 mm expansion
    selected = footprint[ij[:,0],ij[:,1]] & (h > 2.) & (h < 100.)
    if selected.sum() < 500:
        raise ValueError('발 후보의 실제 3D 표면 점이 부족합니다.')
    part = cloud.select_by_index(original_indices[selected].tolist()).voxel_down_sample(1.)
    part, _ = part.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.)
    if len(part.points) < 500:
        raise ValueError('잡음 제거 후 발 후보 점이 부족합니다.')
    labels3d = np.asarray(part.cluster_dbscan(eps=4., min_points=8, print_progress=False))
    valid3d = labels3d[labels3d >= 0]
    if len(valid3d) == 0:
        raise ValueError('발 후보에 연결된 표면이 없습니다.')
    sizes3d = np.bincount(valid3d)
    keep3d = labels3d == int(np.argmax(sizes3d))
    if keep3d.mean() < .8:
        raise ValueError('발 후보가 여러 조각으로 나뉘어 자동 치수를 신뢰하기 어렵습니다.')
    removed_isolated = int((~keep3d).sum())
    part = part.select_by_index(np.flatnonzero(keep3d).tolist())
    diagnostics = dict(removed_isolated_points=removed_isolated,method='elevated XY footprint plus local-floor residual',
                       local_floor_z_coefficients=coef.tolist(), seed_height_mm=seed_height,
                       retained_height_above_local_floor_mm=[2,100],
                       footprint_grid_mm=step, footprint_expansion_mm=4,
                       seed_component_cells=int(sizes[chosen]), foot_points=len(part.points),
                       caveat='Footprint can omit low toes or include nearby clutter; no anatomy or true dimensions are known.')
    return part, diagnostics


def run(args, out):
    import open3d as o3d
    if args.aligned:
        input_path = Path(args.aligned).expanduser()
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        print('[1-4/6] 기존 A4 정렬 점군을 불러옵니다. 배율/A4 검출은 재실행하지 않습니다.', flush=True)
        cloud = o3d.io.read_point_cloud(str(input_path))
        cloud.remove_non_finite_points()
        if len(cloud.points) < 1000:
            raise ValueError('정렬 점군이 비어 있거나 부족합니다.')
        aligned = np.asarray(cloud.points).copy()
        T = np.eye(4)
        best = []
        board_uv = np.array([[-148.5,-105,0],[148.5,-105,0],[148.5,105,0],[-148.5,105,0],[-148.5,-105,0]])
        alignment = dict(input_aligned_cloud=str(input_path), world_to_a4=T.tolist(),
                         input_frame='already A4 aligned in mm; no scale revalidation',
                         board_corners_a4_mm=board_uv[:4].tolist())
        o3d.io.write_point_cloud(str(out/'scene_a4_mm.ply'),cloud)
    else:
        import cv2
        dense = Path(args.dense).expanduser()
        required = [dense/'fused.ply', dense/'images', dense/'sparse']
        for p in required:
            if not p.exists():
                raise FileNotFoundError('필수 경로가 없습니다: '+str(p))
        txt = out/'model_txt'
        txt.mkdir()
        print('[1/6] COLMAP 카메라 정보 읽기', flush=True)
        subprocess.run(['colmap', 'model_converter', '--input_path', str(dense/'sparse'),
                        '--output_path', str(txt), '--output_type', 'TXT'], check=True,
                       stdout=subprocess.DEVNULL)
        views = read_model(txt)
        if len(views) < 3:
            raise ValueError('등록된 카메라가 3대 미만입니다.')
        cloud = o3d.io.read_point_cloud(str(dense/'fused.ply'))
        cloud.remove_non_finite_points()
        if len(cloud.points) < 1000:
            raise ValueError('점군이 너무 적습니다.')
        raw = np.asarray(cloud.points)
        print('[2/6] 가장 넓게 복원된 평면을 바닥 후보로 찾기', flush=True)
        extent = np.linalg.norm(np.percentile(raw, 95, axis=0)-np.percentile(raw, 5, axis=0))
        sample = cloud.voxel_down_sample(extent/700)
        o3d.utility.random.seed(0)
        plane, inliers = sample.segment_plane(distance_threshold=extent*.003, ransac_n=3, num_iterations=2000)
        if len(inliers)/len(sample.points) < .15:
            raise ValueError('안정적인 바닥 평면이 없습니다.')
        plane = np.array(plane)
        plane /= np.linalg.norm(plane[:3])
        n, d = plane[:3], plane[3]
        if np.median([v['C'] @ n+d for v in views]) < 0:
            n, d = -n, -d
        print('[3/6] 왜곡 보정 사진에서 A4 찾기', flush=True)
        detections = out/'detection'
        detections.mkdir()
        candidates = []
        indices = np.unique(np.linspace(0, len(views)-1, min(100, len(views))).astype(int))
        for count, idx in enumerate(indices):
            v = views[idx]
            path = dense/'images'/v['name']
            if not path.is_file():
                continue
            im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if im.shape[1] != v['w'] or im.shape[0] != v['h']:
                raise ValueError('사진 크기와 카메라 크기가 다릅니다. dense/images 원본을 사용하세요.')
            debug = im.copy()
            for q in find_quads(im):
                xyz = plane_intersections(q, v, n, d)
                a = rectangle_candidate(xyz, n) if xyz is not None else None
                color = (0, 180, 255)
                if a is not None:
                    a.update(view=int(idx), name=v['name'])
                    candidates.append(a)
                    color = (0, 255, 0)
                cv2.polylines(debug, [q.astype(np.int32)], True, color, 3)
            if max(debug.shape[:2]) > 1600:
                debug = cv2.resize(debug, None, fx=1600/max(debug.shape[:2]), fy=1600/max(debug.shape[:2]))
            cv2.imencode('.jpg', debug)[1].tofile(str(detections/f'{idx:04d}.jpg'))
            if count % 10 == 0:
                print(f'  사진 {count+1}/{len(indices)}, A4 후보 {len(candidates)}', flush=True)
        center, basis, scale, best = consensus(candidates, views)
        print(f'[4/6] A4 정렬: 일치 사진 {len(best)}장, 배율 {scale:.5f} mm/unit', flush=True)
        board_uv = np.array([[-148.5, -105, 0], [148.5, -105, 0], [148.5, 105, 0], [-148.5, 105, 0], [-148.5, -105, 0]])
        aligned = (raw-center) @ basis*scale
        T = np.eye(4)
        T[:3, :3] = scale*basis.T
        T[:3, 3] = -scale*basis.T@center
        # Original data are untouched; all output has a unique timestamp directory.
        cloud.transform(T)
        o3d.io.write_point_cloud(str(out/'scene_a4_mm.ply'), cloud)
        alignment = dict(scale_mm_per_unit=scale, world_to_a4=T.tolist(),
                         consensus_images=[b['name'] for b in best],
                         floor_assumption='largest plane is floor; not semantically verified',
                         board_corners_a4_mm=board_uv[:4].tolist())
        (out/'alignment.json').write_text(json.dumps(alignment, indent=2), encoding='utf-8')
    print('[5/6] 발 후보 분리 및 치수 계산 (표시 좌표는 A4 기준 유지)', flush=True)
    alignment['world_to_foot'] = T.tolist()  # saved foot_candidate frame, legacy key
    alignment['axis_note'] = 'Display and saved PLY: A4 long edge X, short edge Y, up Z, origin A4 center; axis signs arbitrary between separate scans.'
    np.savetxt(out/'a4_corners_mm.csv', board_uv[:4], delimiter=',', header='X_mm,Y_mm,Z_mm', comments='')
    # Keep a local scene for diagnostics if extraction fails before a candidate exists.
    local = ((np.abs(aligned[:, 0]) < 200) & (np.abs(aligned[:, 1]) < 155)
             & (aligned[:, 2] > -15) & (aligned[:, 2] < 180))
    display_cloud = cloud.select_by_index(np.flatnonzero(local).tolist())
    if not len(display_cloud.points):
        display_cloud = cloud
    result = dict(status='MEASUREMENT_FAILED', length_mm=None, width_mm=None,
                  midfoot_dorsum_height_mm=None, a4_consensus_images=len(best) if not args.aligned else None,
                  display_frame='A4', measurement_frame='A4 X for heel-edge length; PCA for width/height', length_reference=args.length_reference)
    try:
        part, diagnostics = segment_foot_from_floor(cloud)
        result['segmentation'] = diagnostics
        (out/'segmentation.json').write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        # IMPORTANT: never rotate the saved or displayed cloud into the PCA frame.
        display_cloud = part
        o3d.io.write_point_cloud(str(out/'foot_candidate_mm.ply'), part)
        p = np.asarray(part.points).copy()
        result['candidate_span_a4_mm'] = np.round(np.diff(np.percentile(p, [1, 99], axis=0), axis=0)[0], 2).tolist()
        if np.mean(p[:, 2] > 95) > .12:
            raise ValueError('다리/발목이 많이 섞였거나 높이 절단에 걸렸습니다.')
        measure_points, rot = foot_measurement_frame(p)
        internal_T = np.eye(4)
        internal_T[:3, :3] = rot.T
        alignment['world_to_measurement'] = (internal_T @ T).tolist()
        result['candidate_span_measurement_mm'] = np.round(np.diff(np.percentile(measure_points, [1, 99], axis=0), axis=0)[0], 2).tolist()
        # Measure existing width/height as before. For edge mode, a short observed
        # heel-to-toe span must not block the anchored length calculation.
        if args.length_reference == 'heel_edge':
            anchor = heel_edge_length(p, aligned, args.heel_edge)
            candidate = measure(measure_points, skip_length_check=True)
            result.update(candidate)
            result['observed_span_length_mm'] = candidate['length_mm']
            result.update(anchor)
            result['definitions']['length'] = anchor['length_definition']
        else:
            result.update(measure(measure_points))
    except ValueError as exc:
        result['reason'] = str(exc)
        (out/'failure.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print('치수 계산 실패:', exc, '\n진단 화면은 계속 표시합니다.', flush=True)
    result['warnings'] = [
        'Elevated-footprint segmentation is experimental; low toes may be lost and floor or ankle may remain.',
        'Axes change does not repair A4 detection, scale, missing surfaces, or foot segmentation.',
        'Heel-edge length assumes heel touches a short A4 edge and foot parallels A4 X; contact is not verified.',
        'Observed toe is trimmed by 1 percent; missing toes or segmentation loss can still shorten length.',
        'Width and midfoot height still use the original candidate PCA definition, not the new anchored midpoint.',
        'No anatomical front/left/right identification; blank values mean unavailable.'
    ]
    (out/'alignment.json').write_text(json.dumps(alignment, indent=2), encoding='utf-8')
    (out/'measurements.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    p = np.asarray(display_cloud.points)
    colors = np.asarray(display_cloud.colors) if display_cloud.has_colors() else np.tile([.4, .6, .8], (len(p), 1))
    print('[6/6] A4 기준 화면 저장 및 표시\n'+json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    plot_result(p, colors, board_uv, result, out, not args.no_show)
    print('결과 폴더:', out)
    return 0 if result['status'] == 'UNVALIDATED_ESTIMATE' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length-reference', choices=['heel_edge','observed'], default='heel_edge', help='Default: assume heel contacts A4 short edge; observed retains old length')
    parser.add_argument('--heel-edge', choices=['auto','xmin','xmax'], default='auto', help='Heel edge in A4 axes; auto infers side from lower leg points')
    parser.add_argument('--aligned', default=None, help='Existing scene_a4_mm.ply: skip COLMAP/A4 processing')
    parser.add_argument('--dense', default=DEFAULT, help='COLMAP dense/0 folder')
    parser.add_argument('--output', default=None, help='Parent output folder (optional)')
    parser.add_argument('--no-show', action='store_true', help='Save results without opening a window')
    args = parser.parse_args()
    parent = Path(args.output) if args.output else (Path(args.aligned).expanduser().parent/'remeasured' if args.aligned else Path(args.dense)/'auto_results')
    out = parent/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    try:
        return run(args, out)
    except Exception as exc:
        message = f'{type(exc).__name__}: {exc}'
        (out/'failure.json').write_text(json.dumps({'status':'FAILED', 'reason':message}, ensure_ascii=False, indent=2), encoding='utf-8')
        print('\n자동 처리 실패:', message, '\n진단 폴더:', out, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
