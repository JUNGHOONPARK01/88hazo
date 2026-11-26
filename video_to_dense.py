#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""영상 -> 초당 5장 프레임 추출 -> COLMAP(pycolmap) SfM + MVS -> dense 폴더

출력 폴더는 auto_foot_a4.py 가 받는 COLMAP dense/0 과 같은 구조입니다.
  <out>/frames/            추출한 프레임 (frame_00000.jpg ...)
  <out>/dense/fused.ply    밀집 점군
  <out>/dense/images/      왜곡 보정 사진
  <out>/dense/sparse/      왜곡 보정 카메라 (PINHOLE)

사용
  python video_to_dense.py VIDEO OUT_DIR [--fps 5]
  python video_to_dense.py colmap model_converter --input_path A --output_path B --output_type TXT
    (COLMAP 실행 파일이 없을 때 auto_foot_a4.py 의 `colmap model_converter` 호출을 대신함)

필요: opencv, CUDA 지원 pycolmap (예: pycolmap-cuda12), NVIDIA GPU.
SfM/MVS 호출과 설정값은 Colab T4에서 검증된 예전 v4 foot_3d.py 와 같습니다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MAX_IMAGE_SIZE = 1600      # 프레임 저장/특징 추출 최대 변 (v4 와 동일)
MAX_FEATURES = 8192        # SIFT 특징 수 (v4 와 동일)
DENSE_IMAGE_SIZE = 1400    # MVS 최대 변 (v4 와 동일)


def extract_frames(video, out_dir, fps=5.0, max_size=MAX_IMAGE_SIZE):
    """영상 시간 기준으로 1/fps 초마다 한 장씩 저장 (선명도 선별 없음)."""
    import cv2
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('영상을 열 수 없습니다. MP4(H.264)로 변환해서 다시 넣어주세요.')
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not video_fps or video_fps <= 0:
        cap.release()
        raise ValueError('영상의 프레임레이트를 읽을 수 없습니다.')
    interval, next_t, index, saved = 1.0 / fps, 0.0, 0, []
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
            path = out_dir / f'frame_{len(saved):05d}.jpg'
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved.append({'file': path.name, 'frame_index': index, 'time_seconds': round(t, 3)})
            next_t += interval
        index += 1
    cap.release()
    (out_dir.parent / 'frames.json').write_text(json.dumps(
        {'video': str(video), 'video_fps': video_fps, 'extract_fps': fps,
         'total_video_frames': index, 'saved_frames': len(saved), 'frames': saved},
        ensure_ascii=False, indent=2), encoding='utf-8')
    if len(saved) < 3:
        raise ValueError(f'추출한 프레임이 {len(saved)}장뿐입니다. 더 긴 영상을 넣어주세요.')
    return saved


def _has_pose(image):
    pose = image.has_pose
    return pose() if callable(pose) else pose


def reconstruct(frames_dir, work_dir):
    """pycolmap SfM(특징 추출·전체 매칭·증분 복원) + CUDA MVS."""
    import pycolmap
    cuda = getattr(pycolmap, 'has_cuda', False)
    if not (cuda() if callable(cuda) else cuda) or pycolmap.get_num_cuda_devices() < 1:
        raise RuntimeError('CUDA 지원 pycolmap 과 GPU 가 필요합니다. Colab 에서 T4 GPU 런타임을 선택하세요.')
    work = Path(work_dir)
    database, sparse = work / 'database.db', work / 'sparse'
    sparse.mkdir(parents=True, exist_ok=True)
    if database.exists():
        database.unlink()

    print('  [SfM 1/3] SIFT 특징 추출', flush=True)
    pycolmap.extract_features(
        database, frames_dir, camera_mode=pycolmap.CameraMode.PER_FOLDER,
        reader_options={'camera_model': 'SIMPLE_RADIAL'},
        extraction_options={'max_image_size': MAX_IMAGE_SIZE,
                            'sift': {'max_num_features': MAX_FEATURES}},
        device=pycolmap.Device.cpu)
    print('  [SfM 2/3] 전체 프레임 매칭', flush=True)
    pycolmap.match_exhaustive(database, device=pycolmap.Device.cpu)
    print('  [SfM 3/3] 카메라 위치와 희소 점군 추정', flush=True)
    maps = pycolmap.incremental_mapping(database, frames_dir, sparse)
    if not maps:
        raise RuntimeError('SfM 에 실패했습니다. 발과 A4 주위를 겹치게 돌며 찍은 영상이 필요합니다.')
    rec = max(maps.values(), key=lambda r: sum(_has_pose(im) for im in r.images.values()))
    registered = sum(_has_pose(im) for im in rec.images.values())
    total = len(list(Path(frames_dir).glob('*.jpg')))
    selected = work / 'selected_sparse'
    selected.mkdir(exist_ok=True)
    rec.write(selected)
    (work / 'registration.json').write_text(json.dumps(
        {'input_frames': total, 'registered_frames': registered, 'models': len(maps)},
        indent=2), encoding='utf-8')
    print(f'  등록된 프레임 {registered}/{total}', flush=True)

    dense = work / 'dense'
    print('  [MVS 1/3] 왜곡 보정', flush=True)
    pycolmap.undistort_images(dense, selected, frames_dir,
                              undistort_options={'max_image_size': DENSE_IMAGE_SIZE},
                              num_patch_match_src_images=12)
    print('  [MVS 2/3] CUDA 깊이 추정 (patch match)', flush=True)
    pycolmap.patch_match_stereo(dense, options={'max_image_size': DENSE_IMAGE_SIZE,
                                                'geom_consistency': True, 'cache_size': 2.0})
    print('  [MVS 3/3] 깊이 융합 -> fused.ply', flush=True)
    fused = dense / 'fused.ply'
    pycolmap.stereo_fusion(fused, dense, input_type='geometric', output_type='ply',
                           options={'min_num_pixels': 3, 'use_cache': True, 'cache_size': 2.0,
                                    'max_image_size': DENSE_IMAGE_SIZE})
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
    ap.add_argument('--fps', type=float, default=5.0, help='초당 추출 장수 (기본 5)')
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    frames_dir = out / 'frames'
    print(f'  영상에서 초당 {a.fps:g}장 프레임 추출', flush=True)
    saved = extract_frames(a.video, frames_dir, a.fps)
    print(f'  추출 {len(saved)}장', flush=True)
    dense = reconstruct(frames_dir, out)
    print(f'  dense 폴더: {dense}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
