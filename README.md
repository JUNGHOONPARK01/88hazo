# FootFusion | 컴퓨터비전 텀프로젝트 8조

A4를 기준으로 스마트폰 사진과 영상에서 발 치수를 추정하고, 치수와 아치 유형을 바탕으로 신발 후보를 추천하는 수업 프로젝트입니다. 추천값은 실제 착화나 실측을 대체하지 않습니다.

## 전체 프로젝트 파일 및 데이터

**[GitHub Release v1.0.0에서 전체 제출 ZIP 다운로드](https://github.com/JUNGHOONPARK01/88hazo/releases/tag/v1.0.0)**

Release 페이지의 **Assets**에서 약 367 MB의 원본 제출 ZIP을 받으세요. 실행 코드 및 패키지, 시연용 발 사진·영상, 아치 판별 학습·검증 이미지와 라벨, 학습된 모델(best.pt), 발표 자료(PPTX)가 포함되어 있습니다. GitHub가 자동으로 만든 **Source code (zip)**과 저장소의 **Download ZIP**은 소스 코드 묶음이며 전체 제출 ZIP과 다릅니다.

## Google Colab에서 실행

1. [Colab에서 노트북 열기](https://colab.research.google.com/github/JUNGHOONPARK01/88hazo/blob/main/Foot_Colab.ipynb). 영상으로부터 3D를 새로 복원할 때는 **런타임 → 런타임 유형 변경 → T4 GPU**를 선택합니다.
2. 위 Release 원본 ZIP을 풀고 `code_files/foot_integrated.zip`을 준비합니다. 아래 Drive 링크에서도 실행용 ZIP만 받을 수 있습니다(접근 권한 필요). 이 공개 저장소의 **Download ZIP**은 학습 가중치와 이미지가 빠진 소스 묶음이며, 실행용 ZIP과 다릅니다.
3. A4 위에서 뒤꿈치를 짧은 변에 맞추고 발을 긴 변과 나란히 둡니다. 좌측·우측·상단 사진을 2장씩, 발과 종이 주변을 천천히 돈 영상 1개를 준비합니다. 파일 경로를 비워 둔 상태에서 실행하면 프로그램 ZIP → 좌측 → 우측 → 상단 → 영상 순으로 선택합니다. 촬영 대상에 맞춰 **FOOT_SIDE**도 설정합니다. 신발 표는 ZIP에 있는 **shoes_db.csv**를 기본으로 사용합니다.
4. **USE_SAMPLE_PHOTOS**는 끕니다. 학습 가중치 **best.pt**가 없는 소스 기반 ZIP을 쓸 때는 **USE_YOLO_ARCH**도 끕니다. 이때 아치 모델 판별은 건너뜁니다.
5. 끝나면 화면에 표시되는 보고서 또는 결과 ZIP의 **report.html**을 엽니다. **summary.json**, **run_log.txt**로 세부 결과와 실패 단계를 확인할 수 있습니다.

상세 안내: [코드실행방법.md](docs/코드실행방법.md).

## 필요한 파일과 공개 범위

- **공개 GitHub:** 통합 측정·추천·A4 검출 코드, Colab 노트북, 의존성, 신발 표, 아치 학습 스크립트와 설정 예시.
- **Drive 별도 제출 자료 (접근 제한):**
  - [실행용 foot_integrated.zip](https://drive.google.com/file/d/1q-hnqUJHH1svcv5QXHXN1SJGjDE1LMkR/view?usp=drivesdk): 프로그램과 아치 판별 가중치(best.pt), 신발 DB. Colab의 프로그램 ZIP 입력에 사용합니다.
  - [실행 예시 FootFusion_demo_inputs.zip](https://drive.google.com/file/d/1kLMOvMe3WEsyBPuvhTLxkC22oA7jv876/view?usp=drivesdk): 촬영한 사진 6장과 영상 1개. 바깥 ZIP을 먼저 풀고, 좌측·우측·상단 ZIP과 MP4를 Colab의 해당 입력에 각각 넣습니다.
  - 위 두 Drive 링크는 열람 권한이 있는 Google 계정만 사용할 수 있습니다. 전체 제출 자료와 학습 데이터는 위 공개 GitHub Release에 있습니다.
- 신발 썸네일은 재배포 범위를 확인할 수 없어 공개 소스에 포함하지 않았습니다. 기본 치수·추천 로직은 해당 표를 사용하며 썸네일이 없으면 사진이 표시되지 않을 수 있습니다.
- Colab은 실행용 ZIP에서 사진, 영상과 코드를 자동 다운로드하지 않습니다. 로컬에서 선택하거나 사용자가 접근 가능한 Drive 경로를 입력하세요.

## 주요 코드

| 파일 | 역할 |
| --- | --- |
| FootFrame.py, a4_detect/ | A4 기준 2D 길이·폭 추정과 아치 판별 |
| video_to_dense.py | 프레임 선별, COLMAP CUDA 기반 SfM·MVS, 점군 생성 |
| auto_foot_a4.py | 좌표계 정렬 및 발 점군 측정 |
| run_all.py | 단계별 실행, 2D 기반 3D 보정, 결과 취합 |
| shoe_recommender.py, shoes_db.csv | 발 치수 기반 추천과 데이터 |
| training/ | YOLOv8-seg 아치 학습 관련 원본 스크립트와 이식 가능한 설정 |

## 참고 및 한계

- [OpenCV](https://opencv.org/): 영상 처리와 A4 평면 변환. [COLMAP](https://colmap.github.io/)/PyCOLMAP: 다중 시점 3D 복원. [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/): 사전학습 세그멘테이션 모델을 바탕으로 아치 판별용 모델 학습. [Open3D](https://www.open3d.org/): 점군 처리.
- 촬영 간 겹침이 부족하거나 A4가 심하게 가려지면 3D 복원·보정이 실패할 수 있습니다. 이 경우 보고서에서 실패 항목을 확인하세요.
- 프로젝트에는 AI 코딩 보조를 사용했습니다. 외부 라이브러리 및 사전학습 모델의 적용과 결과 분석은 발표자료를 참고하세요.
