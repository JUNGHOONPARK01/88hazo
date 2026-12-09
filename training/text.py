import os
import json

# 클래스 이름 정의
class_name_to_id = {
    "sole": 0  # 필요시 다른 클래스 추가
}

# JSON 파일이 있는 디렉토리 경로
json_dir = os.environ.get("FOOT_LABELME_JSON", "dataset/json")

# 결과 .txt 파일 저장
for filename in os.listdir(json_dir):
    if not filename.endswith(".json"):
        continue

    json_path = os.path.join(json_dir, filename)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    image_width = data.get("imageWidth", 1)
    image_height = data.get("imageHeight", 1)

    yolo_lines = []

    for shape in data["shapes"]:
        label = shape["label"]
        if label not in class_name_to_id:
            class_name_to_id[label] = len(class_name_to_id)

        class_id = class_name_to_id[label]
        points = shape["points"]

        normalized_coords = []
        for x, y in points:
            norm_x = x / image_width
            norm_y = y / image_height
            normalized_coords.append(f"{norm_x:.6f}")
            normalized_coords.append(f"{norm_y:.6f}")

        line = f"{class_id} " + " ".join(normalized_coords)
        yolo_lines.append(line)

    # YOLOv8-seg 라벨 저장 (.txt)
    txt_filename = os.path.splitext(filename)[0] + ".txt"
    txt_path = os.path.join(json_dir, txt_filename)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

print("YOLOv8-seg용 폴리곤 라벨 변환 완료!")