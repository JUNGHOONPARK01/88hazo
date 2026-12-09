import os, sys, glob, json, base64, html, importlib
from pathlib import Path
NANUM = '/usr/share/fonts/truetype/nanum/*.ttf'
MODE_TITLE = {'pca': 'PCA 방식', 'a4': 'A4 뒤꿈치 기준 방식'}

def img_tag(path, width='100%'):
    path = Path(path)
    mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:{mime};base64,{data}" style="width:{width};max-width:100%;border:1px solid #ddd;border-radius:6px;margin:4px 0">'

def fmt(v, unit=' mm'):
    return '–' if v is None else (f'{v:.1f}{unit}' if isinstance(v, (int, float)) else html.escape(str(v)))

def capture_cards(sr, rep, out_dir):
    import matplotlib.pyplot as plt
    cards, original_show = [], plt.show
    def capture(*args, **kwargs):
        fig = plt.gcf()
        path = out_dir / f'cards_{len(cards) + 1}.png'
        fig.savefig(path, dpi=100, facecolor=fig.get_facecolor())
        plt.close(fig)
        cards.append(path)
    plt.show = capture
    try:
        for key in rep['recommendations']:
            sr.show_visual_recommendation_cards(rep, situation_key=key)
    finally:
        plt.show = original_show
    return cards

def _build_report(run, app, log_text, elapsed):
    s = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    r2, modes = s.get('2d', {}), s.get('modes', {})
    status = s.get('status', 'UNKNOWN')
    color = {'OK': '#2E7D32', 'PARTIAL': '#E08A00', 'OK_2D_ONLY': '#E08A00', 'FAILED_2D_3D_ONLY': '#E08A00'}.get(status, '#C62828')
    td = 'style="padding:5px 10px;border-top:1px solid #e5e7eb"'
    h = ['<div style="font-family:NanumGothic,sans-serif;max-width:1100px">',
         '<h2 style="margin-bottom:4px">발 측정 결과 보고서</h2>',
         f'<div style="display:inline-block;padding:4px 10px;border-radius:6px;color:white;background:{color}">{status}</div>',
         '<h3>1. 측정 요약</h3><table style="border-collapse:collapse">']
    common = [('2D 길이', fmt(r2.get('length_mm'))), ('2D 폭(발볼)', fmt(r2.get('width_mm'))),
              ('아치 (YOLO)', html.escape(str(r2.get('arch_label') or r2.get('arch_status'))))]
    frames_json = run / '0_video' / 'frames.json'
    reg_json = run / '0_video' / 'registration.json'
    if frames_json.is_file():
        fj = json.loads(frames_json.read_text(encoding='utf-8'))
        common.append(('영상 프레임', f"초당 {fj['extract_fps']:g}장 → {fj['saved_frames']}장 추출"))
    if reg_json.is_file():
        rj = json.loads(reg_json.read_text(encoding='utf-8'))
        common.append(('COLMAP 등록', f"{rj['registered_frames']}/{rj['input_frames']}장"))
    if (s.get('video') or {}).get('error'):
        common.append(('영상 3D 복원', f"<span style='color:#C62828'>{html.escape(s['video']['error'])}</span>"))
    h += [f'<tr><td style="padding:4px 14px 4px 0;color:#555">{k}</td><td>{v}</td></tr>' for k, v in common]
    h.append('</table>')

    names = list(modes)
    if names:
        h.append('<h3>2. 3D 길이 방식 비교</h3><table style="border-collapse:collapse"><tr style="background:#f1f3f6">'
                 '<th style="padding:5px 10px;text-align:left">항목</th>' +
                 ''.join(f'<th style="padding:5px 10px">{MODE_TITLE[m]}</th>' for m in names) + '</tr>')
        def cell(m, f):
            c = modes[m].get('calibration')
            return f(c) if c else '–'
        rows = [('상태', lambda m: html.escape(modes[m].get('status', ''))),
                ('3D 길이 정의', lambda m: 'PCA 점 범위 (최소~최대)' if m == 'pca' else 'A4 뒤꿈치 변 ~ 발끝'),
                ('3D 원래 길이 / 폭 / 발등 높이', lambda m: (lambda r: f"{fmt(r['length_mm'])} / {fmt(r['width_mm'])} / {fmt(r['midfoot_dorsum_height_mm'])}" if r else '–')(modes[m].get('raw_3d'))),
                ('3D 윤곽 정리 (2D 위 사진 윤곽 밖 점 제거)', lambda m: (lambda o: f"{o['removed_points']} / {o['input_points']}점 제거" if o.get('status') == 'APPLIED' else html.escape('생략: ' + str(o.get('reason', '–'))) if o else '–')(modes[m].get('outline_cleanup') or {})),
                ('보정 배율 길이 / 폭 / 높이', lambda m: cell(m, lambda c: f"x{c['scale']} (길이 비율 하나, 세 축 같음)" if c.get('policy') == 'single_length_ratio' else f"x{c['scale_length_x']} / x{c['scale_width_y']} / x{c['scale_height_z']}")),
                ('보정 후 길이 / 폭', lambda m: cell(m, lambda c: f"{fmt(c['after_calibration']['length_mm'])} / {fmt(c['after_calibration']['width_mm'])}")),
                ('<b>최종 발등 높이</b>', lambda m: f"<b>{fmt((modes[m].get('foot_profile') or {}).get('instep_height_mm'))}</b>"),
                ('경고 / 보정 생략 사유', lambda m: html.escape((modes[m].get('calibration') or {}).get('warning') or modes[m].get('calibration_skipped_reason') or '–'))]
        for label, f in rows:
            h.append(f'<tr><td {td}>{label}</td>' + ''.join(f'<td {td}>{f(m)}</td>' for m in names) + '</tr>')
        note = ('2D 길이·폭이 확정되지 않아 보정과 추천은 생략했고, 3D 원래 치수만 표시합니다.' if status.startswith('FAILED_2D')
                else '최종 길이·폭은 두 방식 모두 2D 값(위 요약)입니다. 방식에 따라 발등 높이와 추천이 달라질 수 있습니다.')
        h.append(f'</table><p style="color:#555;font-size:13px">{note}</p>')

    if str(app) not in sys.path:
        sys.path.insert(0, str(app))
    sys.modules.pop('shoe_recommender', None)
    import matplotlib.font_manager as fm
    for f in glob.glob(NANUM):
        fm.fontManager.addfont(f)
    sr = importlib.import_module('shoe_recommender')
    n = 3 if names else 2
    for m in names:
        rec_path = run / f'4_recommend_{m}' / 'recommendation.json'
        if not rec_path.is_file():
            continue
        rep = json.loads(rec_path.read_text(encoding='utf-8'))['report']
        h.append(f'<h3>{n}. 신발 추천 · {MODE_TITLE[m]}</h3>'
                 f"<p>기본 사이즈 {rep['summary']['base_size_mm']} mm ({html.escape(rep['summary']['sock_label'])}) · "
                 f"{html.escape(rep['summary']['foot_width_type'])}</p>"
                 '<table style="border-collapse:collapse;font-size:13px"><tr style="background:#f1f3f6">'
                 '<th style="padding:5px 8px">상황</th><th>역할</th><th>브랜드 · 모델</th><th>권장 사이즈</th><th>적합도</th><th>가격</th></tr>')
        for key, slots in rep['recommendations'].items():
            for i, it in enumerate(slots):
                h.append(f'<tr><td {td}>{html.escape(sr.SITUATION_LABELS[key]) if i == 0 else ""}</td>'
                         f'<td {td}>{html.escape(it["slot_role"].split("|")[-1].strip())}</td>'
                         f'<td {td}>{html.escape(it["brand"])} {html.escape(it["model"])}</td>'
                         f'<td {td}>{it["recommended_size_mm"]} mm ({html.escape(it["offset_summary"])})</td>'
                         f'<td {td}>{it["match_score"]}</td><td {td}>{it["price_krw"]:,}원</td></tr>')
        h.append('</table>')
        cards = capture_cards(sr, rep, rec_path.parent)
        h.append(f'<details{" open" if m == names[0] else ""}><summary>추천 카드 5장 ({MODE_TITLE[m]})</summary>'
                 + ''.join(img_tag(p) for p in cards) + '</details>')
        n += 1

    h.append(f'<h3>{n}. 2D 결과 (FootFrame)</h3><p style="color:#555;font-size:13px">top = 상단 2장, side-1·2 = 좌측, side-3·4 = 우측</p>')
    d2 = run / '1_2d'
    for p in [d2 / 'summary.jpg', *sorted(d2.glob('top-*.jpg')), *sorted(d2.glob('side-*.jpg'))]:
        if p.is_file():
            h.append(f'<div style="color:#555;margin-top:8px">{p.name}</div>' + img_tag(p))

    h.append(f'<h3>{n + 1}. 3D 결과 (auto_foot_a4)</h3>')
    for m in names:
        d3 = run / f'2_3d_{m}'
        h.append(f'<h4>{MODE_TITLE[m]}</h4>')
        pngs = sorted(d3.glob('*/result.png'))
        h += [img_tag(p) for p in pngs]
        fails = sorted(d3.glob('*/failure.json'))
        if fails:
            reason = json.loads(fails[-1].read_text(encoding='utf-8')).get('reason')
            h.append(f'<p style="color:#C62828">3D 실패 사유: {html.escape(str(reason))}</p>')
        if not pngs and not fails:
            h.append('<p>3D 결과 이미지가 없습니다.</p>')

    h.append(f'<h3>{n + 2}. 실행 정보</h3><p>조건 파이프라인 실행 {elapsed:.0f}초 (공통 2D·설치·업로드·보고서·압축 제외)</p><details><summary>실행 로그 펼치기</summary>'
             f'<pre style="font-size:11px;white-space:pre-wrap">{html.escape(log_text)}</pre></details></div>')
    report = '\n'.join(h)
    (run / 'report.html').write_text('<meta charset="utf-8">' + report, encoding='utf-8')
    return report

def build_report(run, app, log_path, elapsed):
    return _build_report(Path(run), Path(app), Path(log_path).read_text(encoding='utf-8', errors='replace'), elapsed)
