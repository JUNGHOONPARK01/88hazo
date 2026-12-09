# A4 검출 코드 (따로 쓰는 버전)

사진 한 장에서 A4 종이의 네 꼭짓점을 찾는 코드만 모았습니다.

## 들어 있는 것
| 파일 | 설명 |
|---|---|
| `a4_detect.py` | 새로 만든 진입점. 아래 코드를 불러서 A4 결과만 정리합니다. |
| `a4_core/compare_geometry.py` | A4 후보 찾기, A4 모양(직사각형·297:210) 검사, EXIF 초점거리 |
| `a4_core/detector.py` | 1차에서 못 찾았을 때 선분·영역 후보로 다시 찾기, 모서리 근거 검사 |
| `a4_core/a4_light/run.py`, `a4_core/a4_canny_compare/base.py` | 선분 후보와 모서리 점수 |
| `a4_core/foot_compare_1128/original/FootFrame.py` | 위 코드가 쓰는 원래 함수들(사진 읽기, 꼭짓점 순서 등) |

`a4_core` 안의 파일은 **FootFusion 직접 업로드 수정본**(`FootFusion_직접업로드_코랩_코드_수정.zip`)의 `program/a4_core`를 한 글자도 바꾸지 않고 복사했습니다. 발 측정 묶음(`photo_pipeline.py`)과 MobileSAM 연결(`mobile_provider.py`)은 A4 검출에 필요 없어서 넣지 않았습니다.

## 필요한 것
Python 3, `opencv-python`(또는 `opencv-python-headless`), `numpy`, `Pillow`

## 쓰는 법

### 코드에서
```python
import sys
sys.path.insert(0, 'A4검출_코드 폴더 경로')
from a4_detect import find_a4, draw, rectify

r = find_a4('top1.jpg', view='top')      # 위 사진이면 'top', 옆 사진이면 'side'
if r['passed']:
    print(r['corners'])                  # 원본 사진 좌표의 네 꼭짓점
    H = r['homography_px_to_mm']         # 원본 사진 좌표 -> A4 평면 mm
```

### 명령줄
```
python a4_detect.py top1.jpg top2.jpg --view top --out 결과폴더
```
`결과폴더`에 A4를 그린 사진(`*_a4.jpg`), 위에서 본 모습으로 편 사진(`*_a4_rectified.jpg`), 결과 JSON(`a4_results.json`)이 저장됩니다.

## 돌려주는 값 (`find_a4`)
| 키 | 뜻 |
|---|---|
| `found` | A4 사각형을 찾았는지 |
| `passed` | A4 검증(모양과 모서리 근거)을 통과했는지. `False`면 측정에 쓰지 않는 것이 안전합니다. |
| `corners` | 원본 사진 좌표의 네 꼭짓점. 화면 기준 시계 방향, x+y가 가장 작은 점부터 |
| `long_edge_first_corners` | 첫 변이 A4 긴 변(297 mm)이 되도록 돌린 네 꼭짓점 |
| `homography_px_to_mm` | 원본 사진 좌표를 A4 평면 mm(x 0~297, y 0~210)로 옮기는 3×3 행렬 |
| `corners_working`, `working_size`, `scale_to_original` | 내부 작업 사진(긴 변 950 px) 기준 값과 배율 |
| `route` | `geometry_v1`(1차 검출) 또는 `visible_edges_pose`(다시 찾기) |
| `reason`, `score`, `geometry` | 판정 근거(모양 오차, 모서리 각도 차이, 변 비율, 초점거리 비율) |

## 알아 둘 점
- 사진은 원래 코드처럼 긴 변 950 px로 줄여서 검출합니다. `corners`는 원본 크기로 되돌린 값입니다.
- `view`를 `'top'`/`'side'`로 맞게 넣으면 FootFusion과 똑같은 결과가 나옵니다. `'unknown'`도 되지만, 다시 찾기 경로에서는 결과가 달라질 수 있습니다.
- 다시 찾기 경로는 발이 가린 A4 변을 판단할 때 발 윤곽을 씁니다. 그래서 `detector.py` 안의 발 관련 함수도 그대로 들어 있습니다. 따로 부를 필요는 없습니다.
- `homography_px_to_mm`의 x=0 쪽이 뒤꿈치 쪽이라는 보장은 없습니다. 뒤꿈치 방향은 발 측정 코드에서 정합니다.
- `run`, `base`, `detector`, `compare_geometry`, `FootFrame`이라는 이름으로 모듈을 불러옵니다. 같은 이름의 내 모듈이 있으면 충돌할 수 있습니다.
- `focal_px`(원본 사진 기준 초점거리, px)를 비우면 사진의 EXIF에서 읽고, 없으면 정해진 범위에서 찾습니다.

## 확인한 것
세트 1~3 사진 18장(위 6장, 옆 12장)에서 꼭짓점, 통과 여부, 경로가 FootFusion 2D 실행 결과와 18장 모두 똑같았습니다.
