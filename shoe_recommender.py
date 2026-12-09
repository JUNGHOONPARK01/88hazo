import os
import csv
import math
import re
import textwrap
import platform
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# =====================================================================
# [0. Matplotlib 한글 폰트 설정]
# =====================================================================
if platform.system() == "Windows":
    plt.rcParams["font.family"] = "Malgun Gothic"
elif platform.system() == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
else:
    plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

# =====================================================================
# [1. KS M 6681 기반 기준 상수 및 양말·앞코 여유·내부 폭 파라미터]
# =====================================================================
ARCH_INPUT_NORMALIZER = {
    "low": "낮은 아치", "낮은 아치": "낮은 아치", "평발": "낮은 아치",
    "normal": "일반 아치", "일반 아치": "일반 아치", "정상": "일반 아치",
    "high": "높은 아치", "높은 아치": "높은 아치", "요족": "높은 아치"
}

SITUATION_LABELS = {
    "daily": "① 데일리 / 라이프스타일",
    "running": "② 러닝 / 마라톤 퍼포먼스",
    "training": "③ 헬스 / 인도어 트레이닝",
    "outdoor": "④ 아웃도어 / 고프코어",
    "classic": "⑤ 클래식 / 비즈니스 캐주얼"
}

# 양말 종류별 착화 시 물리적 두께 증가량 (mm)
SOCK_THICKNESS_MM = {
    "thin":   {"length": 1.0, "width": 1.5, "label": "얇은 양말"},
    "normal": {"length": 1.5, "width": 2.5, "label": "일반 양말"},
    "thick":  {"length": 2.5, "width": 4.0, "label": "두꺼운 양말"}
}

# 보행 시 앞코 여유 공간(Toe Room, 권장 10~15mm) 및 착화 핏 선호도 (mm)
FIT_PREFERENCE_MM = {
    "snug":    {"length": 7.0,  "label": "딱 맞는 핏"},
    "regular": {"length": 12.0, "label": "표준 여유 핏"},
    "relaxed": {"length": 17.0, "label": "넉넉한 핏"}
}

# KS M 6681 맨발 기준 대비 신발 라스트 내부 폭 설계 여유 (mm)
INTERNAL_WIDTH_CLEARANCE_MM = 2.5

# KS M 6681 공식 발길이 1mm당 발볼 비례 계수 (5mm당 1.25mm 증가)
KS_M_6681_WIDTH_SLOPE = 0.25

# 갑피 소재 신축성에 따른 추가 허용 폭 (mm)
UPPER_FLEX_TOLERANCE_MM = {
    "high": 2.5,    # 오픈 메쉬 / 엔지니어드 니트
    "medium": 1.2,  # 스웨이드 / 소프트 가죽
    "low": 0.3      # 단단한 가죽 / 고어텍스 / 케이지
}


def normalize_arch_label(raw_arch):
    """영문/한글 아치 분류 결과를 DB 표준 명칭으로 통일"""
    if not raw_arch:
        return None
    return ARCH_INPUT_NORMALIZER.get(str(raw_arch).strip().lower(), "일반 아치")


def get_base_model_key(brand, model):
    """동일 모델의 일반(D)/와이드(2E) 버전 중복 추천 방지용 기본 모델 키 생성"""
    m = re.sub(r"\(.*?\)", "", model)
    m = re.sub(r"\b(wide|2e|4e)\b", "", m, flags=re.IGNORECASE)
    m = re.sub(r"\s+", " ", m).strip().lower()
    return f"{brand.strip().lower()}::{m}"


def load_shoe_database(csv_path="shoes_db.csv"):
    """외부 CSV 데이터베이스(shoes_db.csv)에서 5대 유효 카테고리 모델 로드"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, csv_path)

    database = []
    with open(full_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sit = row["situation"].strip()
            if sit not in SITUATION_LABELS:
                continue

            database.append({
                "id": int(row["id"]),
                "situation": sit,
                "track": row["track"].strip(),
                "brand": row["brand"].strip(),
                "model": row["model"].strip(),
                "base_model_key": get_base_model_key(row["brand"], row["model"]),
                "width_grade": row["width_grade"].strip(),
                "std_width_260": float(row["std_width_260"]),
                "len_offset_mm": int(row["len_offset_mm"]),
                "upper_flex": row["upper_flex"].strip(),
                "min_size": int(row["min_size"]),
                "max_size": int(row["max_size"]),
                "best_arch": [a.strip() for a in row["best_arch"].split("|")],
                "popularity": float(row["popularity"]),
                "price_krw": int(row["price_krw"]),
                "data_source": row["data_source"].strip(),
                "desc": row["desc"].strip()
            })
    return database


def get_base_shoe_size(length_mm, sock_type="normal", fit_preference="regular"):
    """
    KS M 6681 및 생체역학 앞코 여유(Toe Room) 기반 기본 사이즈 산출 (200~320mm, 5mm 단위)
    - 맨발 길이 + 양말 두께 + 보행 시 앞코 여유(기본 +12.0mm)를 합산해 5mm 단위 반올림
    - 예시: 230mm 맨발 + 일반 양말(1.5mm) + 표준 여유(12.0mm) = 243.5mm -> 기본 245mm
    """
    sock = SOCK_THICKNESS_MM.get(sock_type, SOCK_THICKNESS_MM["normal"])
    fit = FIT_PREFERENCE_MM.get(fit_preference, FIT_PREFERENCE_MM["regular"])
    effective_length = length_mm + sock["length"] + fit["length"]
    min_bare_size = int(math.ceil(length_mm / 5.0) * 5)
    rounded_size = int(math.floor((effective_length + 2.5) / 5.0) * 5)
    size = max(min_bare_size, rounded_size)
    return max(200, min(320, size))


# =====================================================================
# [2. KS M 6681 적합도 점수 계산 및 3-슬롯 추천 알고리즘]
# =====================================================================
def evaluate_shoe_compatibility(shoe, foot_profile):
    """2D/3D 공통 발 정보 + 양말 두께 + 앞코 여유 + 내부 폭 여유 기반 사이즈 및 적합도 산출"""
    length_mm = foot_profile["length_mm"]
    width_mm = foot_profile["width_mm"]
    arch_type = normalize_arch_label(foot_profile.get("arch_type"))
    instep_mm = foot_profile.get("instep_height_mm")
    sock_type = foot_profile.get("sock_type", "normal")
    fit_pref = foot_profile.get("fit_preference", "regular")
    sock = SOCK_THICKNESS_MM.get(sock_type, SOCK_THICKNESS_MM["normal"])

    base_size = get_base_shoe_size(length_mm, sock_type, fit_pref)

    # 착화 시 유효 발볼 (맨발 계측 발볼 + 양말 두께)
    effective_width_mm = width_mm + sock["width"]

    # KS M 6681 비례 스케일링 (5mm당 1.25mm) + 신발 내부 폭 설계 여유 (+2.5mm)
    shoe_internal_width = (
        shoe["std_width_260"]
        + KS_M_6681_WIDTH_SLOPE * (base_size - 260)
        + INTERNAL_WIDTH_CLEARANCE_MM
    )
    flex_tol = UPPER_FLEX_TOLERANCE_MM.get(shoe["upper_flex"], 1.0)

    raw_diff = effective_width_mm - shoe_internal_width
    effective_excess = effective_width_mm - (shoe_internal_width + flex_tol)

    # 1. 발볼 초과량 기반 사이즈 보정
    if effective_excess > 4.2:
        width_size_up = 10
        fit_reason = (
            f"내부 허용폭({shoe_internal_width:.1f}mm, {shoe['width_grade']}) 대비 "
            f"착화 발볼({effective_width_mm:.1f}mm)이 넓어 +10mm(일업)"
        )
    elif effective_excess > 0.8:
        width_size_up = 5
        fit_reason = (
            f"내부 허용폭({shoe_internal_width:.1f}mm, {shoe['width_grade']}) 대비 "
            f"착화 발볼({effective_width_mm:.1f}mm) 여유 확보로 +5mm(반업)"
        )
    else:
        width_size_up = 0
        fit_reason = (
            f"내부 허용폭({shoe_internal_width:.1f}mm, {shoe['width_grade']})이 "
            f"착화 발볼({effective_width_mm:.1f}mm)을 편안히 수용"
        )

    # 2. 3D 복원 발등 높이 연동 보정
    instep_size_up = 0
    instep_note = ""
    if instep_mm is not None:
        std_instep_mm = 0.245 * length_mm
        if (instep_mm - std_instep_mm) >= 3.5 and shoe["upper_flex"] == "low" and width_size_up == 0:
            instep_size_up = 5
            instep_note = f" / 3D 높은 발등({instep_mm:.1f}mm) 보정 +5mm"

    # 길이 보정과 체형 보정의 중복 과다 업 방지 (최대 +10mm 일업 상한 적용)
    body_offset = width_size_up + instep_size_up
    raw_total_offset = shoe["len_offset_mm"] + body_offset
    total_offset = min(10, raw_total_offset)
    rec_size = max(200, min(320, base_size + total_offset))

    # 3. 비대칭 가우시안 적합도 점수 산출 (100점 만점 정규화)
    if raw_diff > 0:
        fit_error = max(0.0, raw_diff - flex_tol * 0.4)
        sigma = 3.8
    else:
        fit_error = raw_diff
        sigma = 6.0

    raw_width_score = 45.0 * math.exp(-(fit_error ** 2) / (2.0 * (sigma ** 2)))
    raw_pop_score = shoe["popularity"] * 0.35
    earned_score = raw_width_score + raw_pop_score
    max_possible = 80.0

    if arch_type is not None:
        max_possible += 20.0
        earned_score += (20.0 if arch_type in shoe["best_arch"] else 8.0)

    if instep_mm is not None:
        max_possible += 15.0
        std_instep_mm = 0.245 * length_mm
        earned_score += (6.0 if (instep_mm - std_instep_mm) >= 3.0 and shoe["upper_flex"] == "low" else 15.0)

    final_score = round((earned_score / max_possible) * 100.0, 1)

    if total_offset == 0:
        offset_str = "정사이즈"
    elif raw_total_offset > 10:
        offset_str = f"+{total_offset}mm 업 (최대 일업 상한 적용)"
    else:
        offset_str = f"+{total_offset}mm 업 (길이 +{shoe['len_offset_mm']} / 체형 +{body_offset})"

    return {
        "id": shoe["id"],
        "situation": shoe["situation"],
        "track": shoe["track"],
        "brand": shoe["brand"],
        "model": shoe["model"],
        "base_model_key": shoe["base_model_key"],
        "width_grade": shoe["width_grade"],
        "std_width_260": shoe["std_width_260"],
        "shoe_internal_width_mm": round(shoe_internal_width, 1),
        "recommended_size_mm": rec_size,
        "offset_summary": offset_str,
        "match_score": final_score,
        "popularity": shoe["popularity"],
        "price_krw": shoe["price_krw"],
        "fit_reason": fit_reason + instep_note,
        "data_source": shoe["data_source"],
        "desc": shoe["desc"]
    }


def select_3_role_slots(candidates):
    """역할별 3-슬롯 할당 (1: 체형 맞춤 픽 / 2: 인기 트렌드 픽 / 3: 가성비 추천 픽)"""
    if not candidates:
        return []

    prices = [c["price_krw"] for c in candidates]
    min_p, max_p = min(prices), max(prices)
    avg_p = sum(prices) / len(prices)

    for c in candidates:
        price_affordability = ((max_p - c["price_krw"]) / (max_p - min_p)) * 100.0 if max_p > min_p else 100.0
        c["value_score"] = round(0.55 * c["match_score"] + 0.45 * price_affordability, 1)
        c["saved_krw"] = int(round(avg_p - c["price_krw"], -2))

    used_ids = set()
    used_base_models = set()
    slots = []

    # 1. Slot 1: 체형 맞춤 픽
    best_fit_sorted = sorted(candidates, key=lambda x: (x["match_score"], x["popularity"]), reverse=True)
    slot1 = best_fit_sorted[0].copy()
    slot1["slot_role"] = "Best Fit | 체형 맞춤 픽"
    slot1["badge_color"] = "#1E88E5"
    used_ids.add(slot1["id"])
    used_base_models.add(slot1["base_model_key"])
    slots.append(slot1)

    # 2. Slot 2: 인기 트렌드 픽
    trend_pool = [
        c for c in candidates
        if c["id"] not in used_ids and c["base_model_key"] not in used_base_models and c["track"] == "popular"
    ]
    if not trend_pool:
        trend_pool = [c for c in candidates if c["id"] not in used_ids and c["base_model_key"] not in used_base_models]

    if trend_pool:
        trend_sorted = sorted(trend_pool, key=lambda x: (x["popularity"], x["match_score"]), reverse=True)
        slot2 = trend_sorted[0].copy()
        slot2["slot_role"] = "Best Trend | 인기 트렌드 픽"
        slot2["badge_color"] = "#E53935"
        used_ids.add(slot2["id"])
        used_base_models.add(slot2["base_model_key"])
        slots.append(slot2)

    # 3. Slot 3: 가성비 추천 픽
    value_pool = [
        c for c in candidates
        if c["id"] not in used_ids and c["base_model_key"] not in used_base_models and c["price_krw"] <= avg_p
    ]
    if not value_pool:
        value_pool = [c for c in candidates if c["id"] not in used_ids and c["base_model_key"] not in used_base_models]

    if value_pool:
        value_sorted = sorted(value_pool, key=lambda x: (x["value_score"], -x["price_krw"]), reverse=True)
        slot3 = value_sorted[0].copy()
        slot3["slot_role"] = "Best Value | 가성비 추천 픽"
        slot3["badge_color"] = "#2E7D32"
        slots.append(slot3)

    return slots


def recommend_shoes(foot_profile, csv_path="shoes_db.csv", target_situation="all"):
    """2D/3D 통합용 메인 추천 함수"""
    db = load_shoe_database(csv_path)
    length_mm = foot_profile["length_mm"]
    width_mm = foot_profile["width_mm"]
    sock_type = foot_profile.get("sock_type", "normal")
    fit_pref = foot_profile.get("fit_preference", "regular")
    sock = SOCK_THICKNESS_MM.get(sock_type, SOCK_THICKNESS_MM["normal"])
    fit = FIT_PREFERENCE_MM.get(fit_pref, FIT_PREFERENCE_MM["regular"])

    base_size = get_base_shoe_size(length_mm, sock_type, fit_pref)

    # KS M 6681 남자용 D등급(표준) 기준선: 260mm 기준 100.0mm, 5mm당 1.25mm 증감
    std_ks_d_width = 100.0 + KS_M_6681_WIDTH_SLOPE * (length_mm - 260.0)
    diff_w = width_mm - std_ks_d_width
    if diff_w >= 3.0:
        width_desc = f"발볼 넓음 (KS M 6681 D표준 {std_ks_d_width:.1f}mm 대비 +{diff_w:.1f}mm)"
    elif diff_w <= -3.0:
        width_desc = f"발볼 좁음 (KS M 6681 D표준 {std_ks_d_width:.1f}mm 대비 {diff_w:.1f}mm)"
    else:
        width_desc = f"표준 발볼 (KS M 6681 D표준 {std_ks_d_width:.1f}mm 대비 {diff_w:+.1f}mm)"

    situations = list(SITUATION_LABELS.keys()) if target_situation == "all" else [target_situation]
    slot_recommendations = {}

    for sit in situations:
        sit_all = [s for s in db if s["situation"] == sit]
        size_filtered = [s for s in sit_all if s["min_size"] <= base_size <= s["max_size"]]
        target_pool = size_filtered if len(size_filtered) >= 3 else sit_all

        candidates = [evaluate_shoe_compatibility(s, foot_profile) for s in target_pool]
        slot_recommendations[sit] = select_3_role_slots(candidates)

    return {
        "summary": {
            "length_mm": round(length_mm, 1),
            "width_mm": round(width_mm, 1),
            "effective_width_mm": round(width_mm + sock["width"], 1),
            "sock_label": sock["label"],
            "sock_width_mm": sock["width"],
            "fit_label": fit["label"],
            "fit_allowance_mm": fit["length"],
            "instep_height_mm": foot_profile.get("instep_height_mm"),
            "arch_type": normalize_arch_label(foot_profile.get("arch_type")),
            "base_size_mm": base_size,
            "foot_width_type": width_desc,
            "total_db_count": len(db)
        },
        "recommendations": slot_recommendations
    }


# =====================================================================
# [3. 로컬 신발 이미지 로더 (고정 비율 캔버스 정렬) & 5대 카테고리 UI]
# =====================================================================
def load_shoe_image_rgb(shoe_item, img_dir="shoe_images", canvas_w=600, canvas_h=400):
    """shoe_images 폴더의 사진을 600x400 흰색 캔버스 정중앙에 비율 유지 정렬"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    folder_path = os.path.join(base_dir, img_dir)

    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    for ext in [".jpg", ".png", ".webp", ".jpeg"]:
        path = os.path.join(folder_path, f"{shoe_item['id']}{ext}")
        if os.path.isfile(path):
            img_array = np.fromfile(path, np.uint8)
            bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                scale = min((canvas_w - 40) / w, (canvas_h - 40) / h)
                new_w, new_h = int(w * scale), int(h * scale)
                resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

                y_off = (canvas_h - new_h) // 2
                x_off = (canvas_w - new_w) // 2
                canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
                return canvas

    return canvas


def show_visual_recommendation_cards(report, situation_key="daily"):
    """
    [5대 카테고리 인터랙티브 전환 대시보드]
    하단 5개 버튼 클릭 또는 키보드(숫자 1~5 / 좌우 방향키 ←, →)로 실시간 전환합니다.
    """
    s = report["summary"]
    sit_keys = list(SITUATION_LABELS.keys())
    state = {"idx": sit_keys.index(situation_key) if situation_key in sit_keys else 0}

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 9.5),
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.04, "wspace": 0.10}
    )
    fig.patch.set_facecolor("#F4F6F9")
    plt.subplots_adjust(left=0.03, right=0.97, bottom=0.12, top=0.83)

    buttons = []
    btn_labels = [
        "① 데일리 (1)", "② 러닝 (2)", "③ 헬스/짐 (3)",
        "④ 아웃도어 (4)", "⑤ 클래식 (5)"
    ]
    start_x = 0.03
    gap = 0.015
    btn_width = 0.176

    def render_current_category():
        cur_key = sit_keys[state["idx"]]
        slots = report["recommendations"].get(cur_key, [])
        sit_title = SITUATION_LABELS.get(cur_key, cur_key)

        header_text = (
            f"{sit_title} 맞춤형 추천 결과 (KS M 6681 기준 · {s['total_db_count']}종 DB)\n"
            f"[맨발 계측] 길이 {s['length_mm']}mm · 발볼 {s['width_mm']}mm ({s['fit_label']} · {s['sock_label']} → 기본 {s['base_size_mm']}mm)  "
            f"|  아치: {s['arch_type']}"
        )
        fig.suptitle(header_text, fontsize=13.2, fontweight="bold", y=0.96, color="#1A2530")

        for b_idx, btn in enumerate(buttons):
            if b_idx == state["idx"]:
                btn.ax.set_facecolor("#1A2530")
                btn.label.set_color("white")
                btn.label.set_fontweight("bold")
            else:
                btn.ax.set_facecolor("#E2E8F0")
                btn.label.set_color("#334155")
                btn.label.set_fontweight("normal")

        for idx in range(3):
            ax_img = axes[0, idx]
            ax_txt = axes[1, idx]
            ax_img.clear()
            ax_txt.clear()

            if idx >= len(slots):
                ax_img.axis("off")
                ax_txt.axis("off")
                continue

            item = slots[idx]

            # 1. 상단 이미지 박스
            shoe_rgb = load_shoe_image_rgb(item)
            ax_img.imshow(shoe_rgb, aspect="auto")
            ax_img.set_title(
                f"  {item['slot_role']}  ",
                fontsize=12,
                fontweight="bold",
                color="white",
                backgroundcolor=item.get("badge_color", "#333333"),
                pad=10
            )
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for spine in ax_img.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#DCE1E8")
                spine.set_linewidth(1.5)

            # 2. 하단 상세 스펙 박스
            ax_txt.set_facecolor("white")
            ax_txt.set_xticks([])
            ax_txt.set_yticks([])
            for spine in ax_txt.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#DCE1E8")
                spine.set_linewidth(1.5)

            title_str = f"[{item['brand']}] {item['model']}"
            if len(title_str) > 30:
                title_str = title_str[:28] + ".."
            ax_txt.text(0.05, 0.90, title_str, transform=ax_txt.transAxes, fontsize=11.5, fontweight="bold", color="#111827", va="top")

            price_str = f"{item['price_krw']:,}원"
            if "Best Value" in item["slot_role"] and item.get("saved_krw", 0) > 0:
                price_str += f" (평균 대비 -{item['saved_krw']:,}원)"

            spec_rows = [
                (0.75, "권장 사이즈", f"{item['recommended_size_mm']} mm ({item['offset_summary']})", "#1E88E5"),
                (0.62, "적합도 점수", f"{item['match_score']}점  (발볼 등급: {item['width_grade']})", "#1F2937"),
                (0.49, "출시 정가", price_str, "#2E7D32" if "Best Value" in item["slot_role"] else "#1F2937")
            ]
            for y_pos, label, val, val_color in spec_rows:
                ax_txt.text(0.05, y_pos, f"• {label}", transform=ax_txt.transAxes, fontsize=10.0, fontweight="bold", color="#4B5563", va="top")
                ax_txt.text(0.28, y_pos, f":  {val}", transform=ax_txt.transAxes, fontsize=10.0, fontweight="bold", color=val_color, va="top")

            ax_txt.axhline(0.39, xmin=0.05, xmax=0.95, color="#E5E7EB", linewidth=1.2)

            wrapped_reason = "\n".join(textwrap.wrap(item["fit_reason"], width=27)[:2])
            wrapped_desc = "\n".join(textwrap.wrap(item["desc"], width=27)[:2])

            ax_txt.text(0.05, 0.33, "• 체형 매칭", transform=ax_txt.transAxes, fontsize=9.5, fontweight="bold", color="#4B5563", va="top")
            ax_txt.text(0.26, 0.33, wrapped_reason, transform=ax_txt.transAxes, fontsize=9.5, color="#374151", va="top", linespacing=1.35)

            ax_txt.text(0.05, 0.16, "• 신발 특징", transform=ax_txt.transAxes, fontsize=9.5, fontweight="bold", color="#4B5563", va="top")
            ax_txt.text(0.26, 0.16, wrapped_desc, transform=ax_txt.transAxes, fontsize=9.5, color="#374151", va="top", linespacing=1.35)

        fig.canvas.draw_idle()

    for i, label_txt in enumerate(btn_labels):
        btn_ax = fig.add_axes([start_x + i * (btn_width + gap), 0.025, btn_width, 0.055])
        btn = Button(btn_ax, label_txt, color="#E2E8F0", hovercolor="#CBD5E1")
        btn.label.set_fontsize(10.5)

        def make_on_click(target_idx):
            def on_click(event):
                state["idx"] = target_idx
                render_current_category()
            return on_click

        btn.on_clicked(make_on_click(i))
        buttons.append(btn)

    def on_key(event):
        if event.key in ["1", "2", "3", "4", "5"]:
            state["idx"] = int(event.key) - 1
            render_current_category()
        elif event.key == "right":
            state["idx"] = (state["idx"] + 1) % len(sit_keys)
            render_current_category()
        elif event.key == "left":
            state["idx"] = (state["idx"] - 1) % len(sit_keys)
            render_current_category()

    fig.canvas.mpl_connect("key_press_event", on_key)

    render_current_category()
    plt.show()


# =====================================================================
# [4. 단독 실행 테스트 블록]
# =====================================================================
if __name__ == "__main__":
    sample_foot_profile = {
        "length_mm": 230.0,          # 맨발 측정 길이 (mm)
        "width_mm": 96.0,            # 맨발 측정 발볼 (mm)
        "arch_type": "Normal",       # YOLO 출력 ('Low' / 'Normal' / 'High')
        "instep_height_mm": 58.0,    # 3D 복원 발등 높이 (2D 단독 시 None)
        "sock_type": "normal",       # 양말 두께: 'thin' / 'normal' / 'thick'
        "fit_preference": "regular"  # 착화 핏: 'snug'(+7mm) / 'regular'(+12mm) / 'relaxed'(+17mm)
    }

    report = recommend_shoes(sample_foot_profile)
    s = report["summary"]

    print("\n======================================================================================")
    print(f"   [KS M 6681 기반 5대 카테고리({s['total_db_count']}종) 역할별 3-슬롯 추천 리포트]")
    print("======================================================================================")
    print(f"• 맨발 계측 : 길이 {s['length_mm']}mm | 발볼 {s['width_mm']}mm | 발등높이 {s['instep_height_mm']}mm | 아치 '{s['arch_type']}'")
    print(f"• 착화 보정 : {s['fit_label']}(+{s['fit_allowance_mm']}mm) + {s['sock_label']}(+{s['sock_width_mm']}mm) -> 기본 사이즈 {s['base_size_mm']}mm")
    print(f"• 체형 진단 : {s['foot_width_type']}")
    print("======================================================================================\n")

    for sit_key, slots in report["recommendations"].items():
        print(f"■ {SITUATION_LABELS[sit_key]}")
        print("--------------------------------------------------------------------------------------")
        for item in slots:
            price_str = f"{item['price_krw']:,}원"
            if "Best Value" in item["slot_role"] and item["saved_krw"] > 0:
                price_str += f" (평균 대비 -{item['saved_krw']:,}원 절약 | 가성비 지수 {item['value_score']}점)"

            print(f"  [{item['slot_role']}] (ID {item['id']}) {item['brand']} - {item['model']}")
            print(f"      ▶ 권장 사이즈 : {item['recommended_size_mm']} mm ({item['offset_summary']}) | 적합도 {item['match_score']}점")
            print(f"      ▶ 출시 가격   : {price_str} | 출처: {item['data_source']}")
            print(f"      ▶ 체형 매칭   : {item['fit_reason']}")
        print()

    show_visual_recommendation_cards(report, situation_key="daily")