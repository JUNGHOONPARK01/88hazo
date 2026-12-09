"""A4 검출만 따로 쓰는 진입점.

a4_core 폴더의 코드는 FootFusion(직접 업로드 수정본)의 a4_core를 그대로 복사한 것이고,
이 파일은 그 코드를 불러서 A4 결과만 정리합니다. a4_core 안의 코드는 고치지 않았습니다.

코드에서 쓰기:
    from a4_detect import find_a4
    r = find_a4('top1.jpg', view='top')
    r['passed'], r['corners'], r['homography_px_to_mm']

명령줄:
    python a4_detect.py top1.jpg top2.jpg --view top --out 결과폴더
"""
from pathlib import Path
import argparse
import json
import os
import sys

import numpy as np

CORE = Path(__file__).resolve().parent / 'a4_core'
A4_MM = np.float32([[0, 0], [297, 0], [297, 210], [0, 210]])
_g = _D = None


_NAMES = ('FootFrame', 'base', 'run', 'compare_geometry', 'detector')


def _load():
    """a4_core를 원래 방식(폴더로 이동 후 상대 경로 import)으로 한 번만 불러옵니다.

    불러오는 동안만 같은 이름의 모듈(예: 프로그램 자체의 FootFrame)을 잠시 비켜 두고,
    끝나면 sys.path, sys.modules, 작업 폴더, OpenCV 스레드 수를 원래대로 돌려놓습니다.
    그래서 이 코드를 넣어도 프로그램의 다른 부분이 쓰는 모듈과 설정은 바뀌지 않습니다.
    """
    global _g, _D
    if _g is None:
        import cv2
        threads = cv2.getNumThreads()
        saved_path = list(sys.path)
        saved_mods = {k: sys.modules.pop(k, None) for k in _NAMES}
        cwd = os.getcwd()
        sys.path.insert(0, str(CORE))
        try:
            import compare_geometry as g
            g.init(CORE)
            import detector as D
        finally:
            os.chdir(cwd)
            sys.path[:] = saved_path
            for k, v in saved_mods.items():
                if v is not None:
                    sys.modules[k] = v
                else:
                    sys.modules.pop(k, None)
            cv2.setNumThreads(threads)
        _g, _D = g, D
    return _g, _D


def find_a4(image, view='unknown', focal_px=None):
    """사진 한 장에서 A4를 찾습니다.

    image    : 사진 파일 경로, 또는 OpenCV BGR 배열
    view     : 'top'(위 사진), 'side'(옆 사진), 'unknown'. FootFusion과 같은 결과를 원하면 맞게 넣으세요.
    focal_px : 원본 사진 기준 초점거리(px). 비우면 사진 EXIF에서 읽고, 없으면 범위에서 찾습니다.

    돌려주는 값(dict)
      found   : A4 사각형을 찾았는지
      passed  : A4 검증(모양·모서리 근거)을 통과했는지. False면 측정에 쓰지 않는 것이 안전합니다.
      corners : 원본 사진 좌표의 네 꼭짓점 [[x, y] x 4] (화면 기준 시계 방향, x+y가 가장 작은 점부터)
      long_edge_first_corners : 첫 변이 A4 긴 변(297 mm)이 되도록 돌린 네 꼭짓점
      homography_px_to_mm     : 원본 사진 좌표 -> A4 평면 mm (x 0~297, y 0~210) 3x3 행렬
      route, reason, score, geometry : 어떤 경로로 찾았는지와 판정 근거
    """
    g, D = _load()
    cv = g.cv
    if isinstance(image, (str, Path)):
        path = Path(image)
        original = g.F.read_image(path)
    else:
        path = None
        original = np.ascontiguousarray(image)
    small = g.F.resize_image(original)            # 원래 코드와 같이 긴 변 950 px에서 검출
    h, w = small.shape[:2]
    scale = max(original.shape[:2]) / max(h, w)    # 작업 사진 -> 원본 사진
    if focal_px is not None:
        focus = float(focal_px) / scale
    else:
        focus = g.exif_focal(path, w, h) if path is not None else None
    threads = cv.getNumThreads()
    cv.setNumThreads(1)                            # 원래 코드와 같은 설정으로 검출하고 되돌림
    try:
        r = D.detect(small, view, focus)
    finally:
        cv.setNumThreads(threads)

    out = dict(found=r.get('q') is not None, passed=bool(r.get('passed')), view=view,
               route=r.get('route'), reason=r.get('reason'), score=r.get('score'),
               image_size=[int(original.shape[1]), int(original.shape[0])],
               working_size=[int(w), int(h)], scale_to_original=float(scale),
               focal_px_working=focus)
    geom = r.get('geometry')
    if geom is not None:
        out['geometry'] = dict(error=geom[0], corner_angle_deviation_deg=geom[1],
                               side_ratio=geom[2], focal_relative=geom[3])
    if out['found']:
        q = np.asarray(r['q'], dtype=np.float64)
        ratio = g.geometry(q, w, h)[2]
        long_first = q if (ratio is not None and ratio > 1) else np.roll(q, -1, axis=0)
        out['corners_working'] = q.tolist()
        out['corners'] = (q * scale).tolist()
        out['long_edge_first_corners'] = (long_first * scale).tolist()
        H = cv.getPerspectiveTransform(np.float32(long_first * scale), A4_MM)
        out['homography_px_to_mm'] = H.tolist()
    return out


def draw(image, result):
    """원본 사진에 찾은 A4를 그립니다(원래 코드의 draw_paper 사용)."""
    g, _ = _load()
    status = 'A4 PASS' if result.get('passed') else 'A4 REJECTED'
    return g.F.draw_paper(image, result.get('corners'), status=status)


def rectify(image, result, px_per_mm=2.0):
    """A4를 위에서 본 모습으로 폅니다(긴 변이 가로)."""
    g, _ = _load()
    H = np.asarray(result['homography_px_to_mm'], dtype=np.float64)
    S = np.diag([px_per_mm, px_per_mm, 1.0])
    size = (int(round(297 * px_per_mm)), int(round(210 * px_per_mm)))
    return g.cv.warpPerspective(image, S @ H, size)


def main():
    ap = argparse.ArgumentParser(description='사진에서 A4만 찾습니다.')
    ap.add_argument('photos', nargs='+', type=Path)
    ap.add_argument('--view', default='unknown', choices=('top', 'side', 'unknown'))
    ap.add_argument('--focal-px', type=float, help='원본 사진 기준 초점거리(px). 비우면 EXIF 사용')
    ap.add_argument('--out', type=Path, help='표시 그림과 편 그림을 저장할 폴더')
    a = ap.parse_args()
    g, _ = _load()
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for p in a.photos:
        r = find_a4(p, view=a.view, focal_px=a.focal_px)
        r['photo'] = str(p)
        results.append(r)
        print(json.dumps({k: r[k] for k in ('photo', 'found', 'passed', 'route', 'reason', 'corners') if k in r},
                         ensure_ascii=False), flush=True)
        if a.out and r['found']:
            im = g.F.read_image(p)
            g.cv.imwrite(str(a.out / f'{p.stem}_a4.jpg'), draw(im, r))
            g.cv.imwrite(str(a.out / f'{p.stem}_a4_rectified.jpg'), rectify(im, r))
    if a.out:
        (a.out / 'a4_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
