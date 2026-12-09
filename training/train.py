import os
import shutil
import cv2
from glob import glob
from tqdm import tqdm
from ultralytics import YOLO

# =========================
# 0) 설정
# =========================
DATA_ROOT = os.environ.get("FOOT_DATA_ROOT", "dataset")

IMG_TRAIN_IN = f"{DATA_ROOT}/images/train"
LBL_TRAIN_IN = f"{DATA_ROOT}/labels/train"

IMG_TRAIN_OUT = f"{DATA_ROOT}/images/train_roi"
LBL_TRAIN_OUT = f"{DATA_ROOT}/labels/train_roi"

LBL_VAL = f"{DATA_ROOT}/labels/val"
LBL_TEST = f"{DATA_ROOT}/labels/test"

IMG_SIZE = 512  # ROI crop size
TARGET_CLASS_ID = None  # None이면 유지, 0이면 모두 0으로 강제

RUNS_DIR = "runs/segment"
DATA_YAML = f"{DATA_ROOT}/data.yaml"


# =========================
# 1) runs 삭제(선택)
# =========================
# 공개본은 이전 학습 결과를 자동 삭제하지 않습니다.


# =========================
# 2) 유틸: seg 라벨 파싱/클리핑/검증
# YOLO-seg 라벨: cls x y w h x1 y1 x2 y2 ...
# 모두 0~1 normalized (이미지 기준)
# =========================
def parse_yolo_seg_line(line: str):
    parts = line.strip().split()
    if len(parts) < 7:
        return None  # 최소: cls + 4 bbox + (x1 y1) = 7
    try:
        cls = int(float(parts[0]))
        nums = list(map(float, parts[1:]))
    except:
        return None

    bbox = nums[:4]
    poly = nums[4:]

    # poly는 짝수개여야 함
    if len(poly) < 6 or len(poly) % 2 != 0:
        return None

    return cls, bbox, poly


def clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def clean_labels_in_dir(label_dir: str, force_class_id=None):
    if not os.path.exists(label_dir):
        return

    bad = 0
    fixed = 0
    for path in glob(os.path.join(label_dir, "*.txt")):
        with open(path, "r") as f:
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]

        new_lines = []
        for ln in lines:
            parsed = parse_yolo_seg_line(ln)
            if parsed is None:
                bad += 1
                continue

            cls, bbox, poly = parsed
            if force_class_id is not None:
                cls = int(force_class_id)

            # bbox + poly 모두 클리핑(0~1)
            bbox = [clip01(v) for v in bbox]
            poly = [clip01(v) for v in poly]

            new_line = (
                f"{cls} " +
                " ".join(f"{v:.6f}" for v in (bbox + poly))
            )
            new_lines.append(new_line)

        with open(path, "w") as f:
            f.write("\n".join(new_lines) + ("\n" if new_lines else ""))

        fixed += 1

    print(f"✅ 라벨 정리: {label_dir} (files={fixed}, dropped_lines={bad})")


# val/test도 “seg 포맷 유지”로만 정리
for d in [LBL_VAL, LBL_TEST]:
    clean_labels_in_dir(d, force_class_id=TARGET_CLASS_ID)


# =========================
# 3) ROI CenterCrop + seg polygon 변환 (원본 덮어쓰기 금지)
# =========================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def yolo_norm_to_px(xn, yn, W, H):
    return xn * W, yn * H


def px_to_yolo_norm(x, y, W, H):
    return x / W, y / H


def poly_bbox_from_poly(poly_norm, W, H):
    xs = poly_norm[0::2]
    ys = poly_norm[1::2]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xc = (xmin + xmax) / 2
    yc = (ymin + ymax) / 2
    w = (xmax - xmin)
    h = (ymax - ymin)
    return [xc, yc, w, h]


def center_crop_roi(img, crop_size):
    H, W = img.shape[:2]
    cs = crop_size
    if W < cs or H < cs:
        return None, None  # 너무 작은 이미지는 스킵
    x0 = (W - cs) // 2
    y0 = (H - cs) // 2
    cropped = img[y0:y0+cs, x0:x0+cs]
    return cropped, (x0, y0, cs, cs, W, H)


def transform_poly_for_center_crop(poly_norm, meta):
    x0, y0, cw, ch, W, H = meta
    out = []
    inside_cnt = 0

    for i in range(0, len(poly_norm), 2):
        xn, yn = poly_norm[i], poly_norm[i+1]
        x, y = yolo_norm_to_px(xn, yn, W, H)

        x_c = x - x0
        y_c = y - y0

        if 0 <= x_c <= cw and 0 <= y_c <= ch:
            inside_cnt += 1

        xn_c, yn_c = px_to_yolo_norm(x_c, y_c, cw, ch)
        out.extend([xn_c, yn_c])

    if inside_cnt < 3:
        return None

    out = [clip01(v) for v in out]
    return out


def build_train_roi_dataset():
    ensure_dir(IMG_TRAIN_OUT)
    ensure_dir(LBL_TRAIN_OUT)

    # 대소문자 및 .jpg, .jpeg 파일 모두 안전하게 긁어모으기
    valid_extensions = ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG', '*.png', '*.PNG']
    img_files = []
    for ext in valid_extensions:
        img_files.extend(glob(os.path.join(IMG_TRAIN_IN, ext)))
    img_files = sorted(list(set(img_files))) # 중복 제거 및 정렬

    kept = 0
    dropped = 0

    for img_path in tqdm(img_files, desc="ROI center crop -> train_roi"):
        fn = os.path.basename(img_path)
        
        # 확장자에 구애받지 않고 순수 파일명만 추출하여 .txt 매칭
        stem, _ = os.path.splitext(fn)
        lbl_path = os.path.join(LBL_TRAIN_IN, f"{stem}.txt")
        
        if not os.path.exists(lbl_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            dropped += 1
            continue

        cropped, meta = center_crop_roi(img, IMG_SIZE)
        if cropped is None:
            dropped += 1
            continue

        with open(lbl_path, "r") as f:
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]

        new_lines = []
        for ln in lines:
            parsed = parse_yolo_seg_line(ln)
            if parsed is None:
                continue
            cls, bbox, poly = parsed

            if TARGET_CLASS_ID is not None:
                cls = int(TARGET_CLASS_ID)

            poly_c = transform_poly_for_center_crop(poly, meta)
            if poly_c is None:
                continue

            # polygon으로 bbox 재계산
            bbox_c = poly_bbox_from_poly(poly_c, IMG_SIZE, IMG_SIZE)

            new_line = f"{cls} " + " ".join(f"{v:.6f}" for v in (bbox_c + poly_c))
            new_lines.append(new_line)

        if not new_lines:
            dropped += 1
            continue

        # 새 폴더에 저장할 때도 꼬임 없이 깔끔하게 저장
        out_img = os.path.join(IMG_TRAIN_OUT, fn)
        out_lbl = os.path.join(LBL_TRAIN_OUT, f"{stem}.txt")

        cv2.imwrite(out_img, cropped)
        with open(out_lbl, "w") as f:
            f.write("\n".join(new_lines) + "\n")

        kept += 1

    print(f"✅ train_roi 생성 완료: kept={kept}, dropped={dropped}")


# train 라벨은 클리닝 먼저 (원본 유지)
clean_labels_in_dir(LBL_TRAIN_IN, force_class_id=TARGET_CLASS_ID)

# ROI 데이터셋 생성
build_train_roi_dataset()


# =========================
# 4) 학습 실행 (과적합/장기러닝 방지 세팅)
# =========================
model = YOLO("yolov8m-seg.pt")

model.train(
    data=DATA_YAML,
    task="segment",

    # 운영용 러닝 정책
    epochs=3000,
    patience=150,

    imgsz=IMG_SIZE,     # train_roi가 512이므로 일치
    batch=8,

    pretrained=True,
    freeze=0,           # backbone까지 미세조정해서 일반화 개선
    weight_decay=0.0005,

    # 증강 정책
    augment=True,
    degrees=5.0,
    translate=0.05,
    scale=0.5,
    fliplr=0.5,
    mosaic=0.3,
    copy_paste=0.1,
    erasing=0.2,
    close_mosaic=20,
    multi_scale=True,

    # 저장/로깅
    save=True,
    save_period=50,
    name="seg_train_roi_trainonly_v2",
    device=0,
    workers=4,
    exist_ok=True,
    verbose=True,
    cache=False,
)