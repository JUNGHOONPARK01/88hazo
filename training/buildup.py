import os
import cv2
import albumentations as A
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm

# === 설정 ===
project_dir = Path(os.environ.get("FOOT_DATA_ROOT", "dataset"))
input_img_dir = project_dir / "images/train"
input_lbl_dir = project_dir / "labels/train"
output_img_dir = project_dir / "images/train_aug"
output_lbl_dir = project_dir / "labels/train_aug"
background_dir = project_dir / "background"
n_augment = 10  # 이미지당 증강 개수

# === 증강 파이프라인 ===
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomBrightnessContrast(p=0.4),
    A.Rotate(limit=20, p=0.5),
    A.MotionBlur(blur_limit=5, p=0.2),
], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

# === 배경 이미지 로딩 ===
background_imgs = [cv2.imread(str(p)) for p in background_dir.glob("*") if p.suffix.lower() in ['.jpg', '.png', '.jpeg']]
background_imgs = [bg for bg in background_imgs if bg is not None]
if not background_imgs:
    raise RuntimeError(f"❌ 배경 이미지 없음: {background_dir}")

# === 라벨 로딩 함수 (YOLO polygon 형식)
def load_yolo_seg_labels(txt_path):
    labels = []
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or len(parts[1:]) % 2 != 0:
                continue
            cls_id = int(parts[0])
            coords = list(map(float, parts[1:]))
            polygon = np.array(coords).reshape(-1, 2)  # 정규화 좌표
            labels.append((cls_id, polygon))
    return labels

# === 라벨 저장 함수
def save_yolo_seg_labels(txt_path, label_list):
    with open(txt_path, 'w') as f:
        for cls_id, polygon in label_list:
            flat = ' '.join([f'{x:.6f}' for point in polygon for x in point])
            f.write(f"{cls_id} {flat}\n")

# === 배경 변경 함수
def apply_background_change(image, polygons, background_img):
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    background_img = cv2.resize(background_img, (w, h))
    foreground = cv2.bitwise_and(image, image, mask=mask)
    inv_mask = cv2.bitwise_not(mask)
    background_part = cv2.bitwise_and(background_img, background_img, mask=inv_mask)
    combined = cv2.add(foreground, background_part)
    return combined

# === 저장 폴더 생성 ===
output_img_dir.mkdir(parents=True, exist_ok=True)
output_lbl_dir.mkdir(parents=True, exist_ok=True)

# === 이미지 리스트 ===
image_files = list(input_img_dir.glob("*.jpg")) + list(input_img_dir.glob("*.png"))+list(input_img_dir.glob("*.jpeg"))

for img_path in tqdm(image_files, desc="▶ 증강 중"):
    lbl_path = input_lbl_dir / f"{img_path.stem}.txt"
    if not lbl_path.exists():
        print(f"[⚠️] 라벨 없음: {lbl_path.name}")
        continue

    image = cv2.imread(str(img_path))
    if image is None:
        print(f"[❌] 이미지 로드 실패: {img_path.name}")
        continue

    h, w = image.shape[:2]
    raw_labels = load_yolo_seg_labels(lbl_path)
    if not raw_labels:
        print(f"[⚠️] 유효한 polygon 없음: {lbl_path.name}")
        continue

    for i in range(n_augment):
        # 정규화 polygon → 픽셀 keypoints
        keypoints = []
        for _, poly in raw_labels:
            keypoints.extend([(x * w, y * h) for x, y in poly])

        # 증강 적용
        augmented = transform(image=image, keypoints=keypoints)
        aug_img = augmented['image']
        aug_kpts = augmented['keypoints']

        # keypoints → polygon (픽셀/정규화 둘 다)
        aug_labels = []
        pixel_polygons = []
        idx = 0
        for cls_id, poly in raw_labels:
            pts = aug_kpts[idx:idx + len(poly)]
            pixel_polygons.append(pts)
            norm_pts = [[x / w, y / h] for x, y in pts]
            aug_labels.append((cls_id, norm_pts))
            idx += len(poly)

        # 배경 합성
        bg_img = random.choice(background_imgs)
        aug_img = apply_background_change(aug_img, pixel_polygons, bg_img)

        # 저장
        aug_name = f"{img_path.stem}_aug{i}"
        img_save_path = output_img_dir / f"{aug_name}.jpg"
        lbl_save_path = output_lbl_dir / f"{aug_name}.txt"

        cv2.imwrite(str(img_save_path), aug_img)
        save_yolo_seg_labels(lbl_save_path, aug_labels)
        print(f"✅ 저장 완료: {aug_name}")

print("\n🎉 모든 이미지 증강 완료!")