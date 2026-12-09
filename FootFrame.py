#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FootFrame | 최소 구성, 단일 Python 파일.
실행: python3 FootFrame.py
빠른 기본 분석: 자동 A4 검출 + 치수 측정 + YOLO(설치된 경우)
정밀 오차 검사: python3 FootFrame.py --validate
입력: samples/top/*.jpg, samples/side/*.jpg
출력: results/summary.jpg, (선택) results/all_stages.jpg,
      results/top-1.jpg 등 사진별 단계 이미지, results/results.json
주의: A4 평면 투영값이므로 발의 높이에 따른 시차가 남습니다.
강의자료 API를 응용한 코드이며 강의 예제를 그대로 복사한 것은 아닙니다.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parent; ARCH_KO = {'low': '낮은 아치', 'normal': '보통 아치', 'high': '높은 아치'}
# L01 영상 읽기 및 저장
def find_photos(folder):
    """Find any number of supported photos in a folder (sorted by filename)."""
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    return sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in extensions), key=lambda p: p.name.lower()) if Path(folder).is_dir() else []

def read_image(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'사진이 없습니다: {p}')
    image = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'사진 파일을 읽을 수 없습니다: {p}')
    return image
def save_image(path, image):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); ok, buf = cv2.imencode(p.suffix, image)
    if not ok:
        raise ValueError(f'이미지 인코딩 실패: {p}')
    buf.tofile(str(p))
def draw_paper(image, corners, status=None):
    shown = image.copy()
    if corners is not None:
        points = np.rint(np.asarray(corners)).astype(np.int32)
        if status and ('ESTIMATED' in status or 'PARTIAL' in status or 'INTERSECTION' in status):
            for i in range(4):
                a = points[i].astype(float); b = points[(i + 1) % 4].astype(float)
                for t in np.arange(0.0, 1.0, 0.1):
                    st = a + (b - a) * t; ed = a + (b - a) * min(t + 0.052, 1.0)
                    cv2.line(shown, tuple(np.rint(st).astype(int)), tuple(np.rint(ed).astype(int)), (0, 170, 255), 2, cv2.LINE_AA)
        else:
            cv2.polylines(shown, [points], True, (0, 170, 255), 3)
        for i, (x, y) in enumerate(points):
            cv2.circle(shown, (int(x), int(y)), 6, (20, 60, 240), -1)
            cv2.putText(shown, str(i + 1), (int(x) + 7, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
            cv2.putText(shown, str(i + 1), (int(x) + 7, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    if status:
        cv2.putText(shown, status[:60], (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(shown, status[:60], (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return shown
@dataclass
class A4Refinement:
    corners: np.ndarray; accepted: bool; reason: str; residual_before: float; residual_after: float
    edge_inliers: tuple[int, int, int, int]; edge_sigma_px: tuple[float, float, float, float]
def order_quad(corners):
    p = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    centre = p.mean(axis=0); angles = np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0])
    p = p[np.argsort(angles)]; k = np.argmin(p.sum(axis=1)); p = np.roll(p, -k, axis=0)
    if p[1, 0] < p[3, 0]:
        p = p[[0, 3, 2, 1]]
    return p
def _image_fields(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); gray = cv2.GaussianBlur(lab[:, :, 0], (5, 5), 0)
    return (gray, hsv)
def _safe_bilinear(a, xy):
    h, w = a.shape[:2]; x = np.clip(xy[:, 0], 0, w - 1.01).astype(np.float32)
    y = np.clip(xy[:, 1], 0, h - 1.01).astype(np.float32); x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int); x1 = x0 + 1; y1 = y0 + 1; dx = x - x0; dy = y - y0
    return a[y0, x0] * (1 - dx) * (1 - dy) + a[y0, x1] * dx * (1 - dy) + a[y1, x0] * (1 - dx) * dy + a[y1, x1] * dx * dy
def _line_residuals(gray, hsv, quad, *, search_px=12, samples=145):
    h, w = gray.shape; center = quad.mean(axis=0); all_points = []; all_weights = []; all_scores = []
    for j in range(4):
        a, b = (quad[j], quad[(j + 1) % 4])
        tangent = (b - a) / max(1.0, np.linalg.norm(b - a)); n = np.array([-tangent[1], tangent[0]], float)
        if np.dot(n, center - (a + b) / 2) < 0:
            n = -n
        leng = float(np.linalg.norm(b - a))
        ts = np.linspace(0.06, 0.94, max(50, min(samples, int(leng / 2))), dtype=np.float64)
        mids = a[None, :] + ts[:, None] * (b - a)[None, :]
        offsets = np.arange(-search_px, search_px + 1, dtype=np.float64)
        ps = mids[:, None, :] + offsets[None, :, None] * n[None, None, :]
        outer = ps - 4 * n[None, None, :]; inner = ps + 4 * n[None, None, :]
        inside = (outer[:, :, 0] > 2) & (outer[:, :, 0] < w - 3) & (outer[:, :, 1] > 2) & (outer[:, :, 1] < h - 3) & (inner[:, :, 0] > 2) & (inner[:, :, 0] < w - 3) & (inner[:, :, 1] > 2) & (inner[:, :, 1] < h - 3)
        score = _safe_bilinear(gray, inner.reshape(-1, 2)).reshape(len(ts), len(offsets)) - _safe_bilinear(gray, outer.reshape(-1, 2)).reshape(len(ts), len(offsets))
        inside_sample = np.rint(inner).astype(int); yi = np.clip(inside_sample[:, :, 1], 0, h - 1)
        xi = np.clip(inside_sample[:, :, 0], 0, w - 1); s = hsv[yi, xi, 1].astype(np.float32)
        brightness = _safe_bilinear(gray, inner.reshape(-1, 2)).reshape(len(ts), len(offsets))
        score = np.where(inside & (s < 95) & (brightness > 105), score, -1000000.0)
        best = np.argmax(score, axis=1); strengths = score[np.arange(len(ts)), best]
        valid = strengths > 10; points = ps[np.arange(len(ts)), best][valid]
        strengths = np.clip(strengths[valid], 0, 100); all_points.append(points); all_weights.append(strengths)
        all_scores.append(float(np.median(np.clip(np.max(score, axis=1), -35, 80))))
    return (all_points, all_weights, all_scores)
def _robust_line(points, weights, *, seed=91):
    p = np.asarray(points, dtype=np.float64); w = np.asarray(weights, dtype=np.float64)
    if len(p) < 18:
        return (None, None, None)
    rng = np.random.default_rng(seed); best = None; best_score = -1.0
    for _ in range(180):
        i, j = rng.choice(len(p), size=2, replace=False)
        d = p[j] - p[i]; d = d / max(np.linalg.norm(d), 1e-12); n = np.array([-d[1], d[0]])
        res = np.abs((p - p[i]) @ n); inliers = res < 2.3; score = np.sum(w[inliers])
        if score > best_score:
            best_score = score; best = inliers
    if best is None or best.sum() < 18:
        return (None, None, None)
    q = p[best]; ww = w[best]; ww = np.maximum(1.0, ww)
    centroid = np.average(q, axis=0, weights=ww); X = q - centroid; cov = (X * ww[:, None]).T @ X / ww.sum()
    _, V = np.linalg.eigh(cov); normal = V[:, 0]; sigma = np.sqrt(np.average((X @ normal) ** 2, weights=ww))
    if sigma > 2.5:
        return (None, None, None)
    return ((normal, -float(normal @ centroid)), int(best.sum()), float(max(sigma, 0.2)))
def _intersection(l1, l2):
    A = np.array([l1[0], l2[0]], dtype=float); b = -np.array([l1[1], l2[1]], dtype=float)
    if abs(np.linalg.det(A)) < 0.1:
        return None
    return np.linalg.solve(A, b)
def _support_evidence(gray, hsv, q):
    points, weights, scores = _line_residuals(gray, hsv, q, search_px=3, samples=120)
    return (float(np.mean([np.mean(w) if len(w) > 8 else 0.0 for w in weights])), [len(p) for p in points])
# L06 최소제곱 / L07 RANSAC
def refine_quad(image, quad, *, search_px=12, max_corner_shift_px=18.0) -> A4Refinement:
    p = order_quad(quad)
    def fail(reason, before=0, after=0, n=(0, 0, 0, 0), sig=(0.0, 0.0, 0.0, 0.0)):
        return A4Refinement(p.copy(), False, reason, float(before), float(after), tuple(n), tuple(sig))
    im = np.asarray(image)
    if im.ndim != 3 or im.shape[2] != 3 or min(im.shape[:2]) < 120:
        return fail('invalid_image')
    h, w = im.shape[:2]
    if p[:, 0].min() < 3 or p[:, 0].max() > w - 4 or p[:, 1].min() < 3 or (p[:, 1].max() > h - 4):
        return fail('paper_touches_border')
    gray, hsv = _image_fields(im)
    points, weights, _ = _line_residuals(gray, hsv, p, search_px=search_px); lines = []; ns = []; sig = []
    for j, (edge_points, weight) in enumerate(zip(points, weights)):
        line, n, sigma = _robust_line(edge_points, weight, seed=73 + j)
        if line is None:
            return fail('insufficient_visible_edge', n=tuple((len(x) for x in points)))
        t = p[(j + 1) % 4] - p[j]; f = np.dot(edge_points - p[j], t) / max(1.0, np.dot(t, t))
        if np.percentile(f, 90) - np.percentile(f, 10) < 0.3:
            return fail('insufficient_spread')
        lines.append(line); ns.append(n); sig.append(sigma)
    refined = []
    for j in range(4):
        x = _intersection(lines[(j - 1) % 4], lines[j])
        if x is None:
            return fail('nearly_parallel_edges', n=ns, sig=sig)
        refined.append(x)
    refined = np.array(refined, np.float64); shifts = np.linalg.norm(refined - p, axis=1)
    if np.any(shifts > max_corner_shift_px):
        return fail('corner_shift_too_large', n=ns, sig=sig)
    if not cv2.isContourConvex(refined.astype(np.float32)):
        return fail('nonconvex_quad', n=ns, sig=sig)
    old_area = cv2.contourArea(p.astype(np.float32)); new_area = cv2.contourArea(refined.astype(np.float32))
    if not 0.85 < new_area / max(old_area, 1) < 1.15:
        return fail('area_changed_too_much', n=ns, sig=sig)
    before, bn = _support_evidence(gray, hsv, p); after, an = _support_evidence(gray, hsv, refined)
    if after + 0.25 < before:
        return fail('edge_contrast_worse', before, after, ns, sig)
    return A4Refinement(refined, True, 'accepted', float(before), float(after), tuple(ns), tuple(sig))
@dataclass
class Proposal:
    corners: np.ndarray; confidence: float; edges_supported: int; reason: str
def line_geom(segment):
    p = np.array(segment[:2], dtype=float)
    q = np.array(segment[2:], dtype=float); v = q - p; length = np.linalg.norm(v)
    if length < 1:
        return None
    theta = np.degrees(np.arctan2(v[1], v[0])) % 180; normal = np.array([-v[1], v[0]]) / length
    return (p, q, theta, normal, float(length))
def signed_edge_support(gray, seg, offset=6):
    geom = line_geom(seg)
    if geom is None:
        return 0.0
    p, q, theta, n, length = geom
    h, w = gray.shape; t = np.linspace(0.18, 0.82, 21); c = p[None, :] + t[:, None] * (q - p)[None, :]
    pa = np.rint(c + n * offset).astype(int); pb = np.rint(c - n * offset).astype(int)
    ok = (pa[:, 0] >= 0) & (pa[:, 0] < w) & (pa[:, 1] >= 0) & (pa[:, 1] < h) & (pb[:, 0] >= 0) & (pb[:, 0] < w) & (pb[:, 1] >= 0) & (pb[:, 1] < h)
    if ok.sum() < 15:
        return 0.0
    a = gray[pa[ok, 1], pa[ok, 0]].astype(float); b = gray[pb[ok, 1], pb[ok, 0]].astype(float)
    return float(abs(np.median(a - b)))
def intersect(a, b):
    pa, qa, *_ = line_geom(a)
    pb, qb, *_ = line_geom(b); va = qa - pa; vb = qb - pb; A = np.stack((va, -vb), axis=1)
    if abs(np.linalg.det(A)) < 0.06 * np.linalg.norm(va) * np.linalg.norm(vb):
        return None
    t = np.linalg.solve(A, pb - pa)
    return pa + t[0] * va
def proposal_score(gray, hsv, quad, local_std):
    h, w = gray.shape; x0 = max(0, int(np.floor(np.min(quad[:, 0]))) - 9)
    x1 = min(w, int(np.ceil(np.max(quad[:, 0]))) + 10); y0 = max(0, int(np.floor(np.min(quad[:, 1]))) - 9)
    y1 = min(h, int(np.ceil(np.max(quad[:, 1]))) + 10); region = np.zeros((y1 - y0, x1 - x0), np.uint8)
    qpx = np.rint(quad - np.array([x0, y0])).astype(np.int32); cv2.fillConvexPoly(region, qpx, 1)
    inner = cv2.erode(region, np.ones((17, 17), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if inner.sum() < 0.06 * h * w:
        return None
    gry = gray[y0:y1, x0:x1]; sat = hsv[y0:y1, x0:x1, 1]
    c = gry[inner > 0]; S = sat[inner > 0]; bright = float(np.mean((c > 145) & (S < 83)))
    if bright < 0.18:
        return None
    paper_like = (inner > 0) & (gry > 145) & (sat < 83)
    if np.count_nonzero(paper_like) < 600:
        return None
    smooth = float(np.mean(local_std[y0:y1, x0:x1][paper_like] < 4.0))
    if smooth < 0.67:
        return None
    center = quad.mean(axis=0)
    supports = []; skin_mask = (hsv[:, :, 0] < 30) & (hsv[:, :, 1] > 20) & (hsv[:, :, 2] > 45)
    for j in range(4):
        a, b = (quad[j], quad[(j + 1) % 4]); d = b - a; length = np.linalg.norm(d)
        if length < 55:
            return None
        n = center - (a + b) / 2; n = n / max(np.linalg.norm(n), 1)
        t = np.linspace(0.1, 0.9, 34); c = a[None, :] + t[:, None] * d[None, :]
        inn = np.rint(c + 9 * n[None, :]).astype(int); out = np.rint(c - 9 * n[None, :]).astype(int)
        ok = (inn[:, 0] >= 0) & (inn[:, 0] < w) & (inn[:, 1] >= 0) & (inn[:, 1] < h) & (out[:, 0] >= 0) & (out[:, 0] < w) & (out[:, 1] >= 0) & (out[:, 1] < h)
        inn = inn[ok]; out = out[ok]
        if len(inn) < 18:
            return None
        diff = gray[inn[:, 1], inn[:, 0]].astype(float) - gray[out[:, 1], out[:, 0]].astype(float)
        skin = skin_mask[inn[:, 1], inn[:, 0]]
        supports.append((float(np.percentile(diff, 44)), float(np.mean(diff > 11)), float(np.mean(skin))))
    good = sum((1 for contrast, portion, skin in supports if contrast > 11 and portion > 0.45))
    if good < 3:
        return None
    if any((skin > 0.68 for c, f, skin in supports)):
        return None
    contrast = float(np.sum(np.clip([x[0] for x in supports], -20, 80)))
    return (contrast * 0.15 + bright * 18 + good * 6 + smooth * 14, good)
# L02 직선 검출 / L03 색공간
def detect_a4(image, *, max_lines=30):
    if image is None or image.ndim != 3:
        return None
    im = image; h, w = im.shape[:2]; lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    gray = cv2.GaussianBlur(lab[:, :, 0] + 1.2 * (128 - lab[:, :, 2]), (7, 7), 0)
    gray = np.uint8(np.clip(gray, 0, 255))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); gl = gray.astype(np.float32); local_mean = cv2.blur(gl, (13, 13))
    local_std = np.sqrt(np.maximum(0.0, cv2.blur(gl * gl, (13, 13)) - local_mean * local_mean))
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:
        return None
    lines = raw.reshape(-1, 4); nearH = []; nearV = []
    for p in lines:
        g = line_geom(p)
        if g is None:
            continue
        a, b, ang, n, length = g
        if length < 0.09 * min(h, w):
            continue
        contrast = signed_edge_support(gray, p)
        if contrast < 9:
            continue
        if ang < 35 or ang > 145:
            nearH.append((length * contrast, p))
        elif 48 < ang < 132:
            nearV.append((length * contrast, p))
    if len(nearH) < 2 or len(nearV) < 2:
        return None
    nearH.sort(key=lambda z: z[0], reverse=True); nearV.sort(key=lambda z: z[0], reverse=True)
    hs = [e[1] for e in nearH[:max_lines]]; vs = [e[1] for e in nearV[:max_lines]]; best = None
    for ia, a in enumerate(hs):
        for ib, b in enumerate(hs):
            if ia == ib:
                continue
            ay = np.mean(a[1::2]); by = np.mean(b[1::2])
            if ay + min(h, w) * 0.1 > by:
                continue
            for ic, c in enumerate(vs):
                tl = intersect(a, c); bl = intersect(b, c)
                if tl is None or bl is None:
                    continue
                for id, d in enumerate(vs):
                    if ic == id:
                        continue
                    tr = intersect(a, d); br = intersect(b, d)
                    if tr is None or br is None:
                        continue
                    p = np.array((tl, tr, br, bl), dtype=float)
                    if not np.isfinite(p).all():
                        continue
                    if p[:, 0].min() < w * 0.015 or p[:, 0].max() > w * 0.985 or p[:, 1].min() < h * 0.015 or (p[:, 1].max() > h * 0.985):
                        continue
                    if not cv2.isContourConvex(p.astype(np.float32)):
                        continue
                    area = cv2.contourArea(p.astype(np.float32)) / (h * w)
                    if not 0.085 < area < 0.34:
                        continue
                    lens = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
                    opp = max(lens[0], lens[2]) / min(lens[0], lens[2])
                    opp2 = max(lens[1], lens[3]) / min(lens[1], lens[3])
                    if opp > 1.9 or opp2 > 1.9:
                        continue
                    mean_horizontal = 0.5 * (lens[0] + lens[2]); mean_vertical = 0.5 * (lens[1] + lens[3])
                    if not 0.38 < mean_horizontal / max(mean_vertical, 1) < 2.6:
                        continue
                    score = proposal_score(gray, hsv, p, local_std)
                    if score is None:
                        continue
                    val, valid = score
                    if best is None or val > best.confidence:
                        best = Proposal(p, val, valid, 'unverified_proposal')
    return best
class DetectionFailure(ValueError):
    pass
def resize_image(image, longest=950):
    h, w = image.shape[:2]
    if max(h, w) <= longest:
        return image.copy()
    s = longest / max(h, w)
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
def _candidate_contours(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV); lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB); l = lab[:, :, 0]
    h, w = l.shape; sm = cv2.GaussianBlur(l, (13, 13), 0); local = cv2.GaussianBlur(sm, (0, 0), sigmaX=31)
    mask = np.uint8((sm > local + 7) & (hsv[:, :, 1] < 83)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:12]:
        area = cv2.contourArea(c) / (h * w)
        if not 0.045 < area < 0.55:
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True); approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
        if len(approx) == 4:
            out.append(approx.reshape(4, 2).astype(float))
    return out
def _paper_proof(image, quad):
    h, w = image.shape[:2]; q = order_quad(quad)
    if not np.isfinite(q).all() or np.min(q) < -1 or q[:, 0].max() > w + 1 or (q[:, 1].max() > h + 1):
        return None
    area = cv2.contourArea(q.astype(np.float32)) / (h * w)
    if not 0.055 < area < 0.45:
        return None
    lens = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if min(lens) < 0.13 * min(h, w):
        return None
    if not cv2.isContourConvex(q.astype(np.float32)):
        return None
    if max(lens[0] / lens[2], lens[2] / lens[0], lens[1] / lens[3], lens[3] / lens[1]) > 2.0:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    l = lab[:, :, 0]; hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV); m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, np.rint(q).astype(np.int32), 1); inner = cv2.erode(m, np.ones((21, 21), np.uint8)) > 0
    if inner.sum() < 800:
        return None
    avg = cv2.blur(l, (21, 21))
    std = np.sqrt(np.maximum(0, cv2.blur(l * l, (21, 21)) - avg * avg)); smooth = float(np.mean(std[inner] < 4))
    if smooth < 0.34:
        return None
    paperlike = inner & (std < 4) & (hsv[:, :, 1] < 83); fraction = float(np.mean(paperlike[inner]))
    if fraction < 0.24:
        return None
    center = q.mean(axis=0); supports = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        tangent = b - a
        normal = np.array([-tangent[1], tangent[0]], float); normal /= max(np.linalg.norm(normal), 1)
        if np.dot(normal, center - 0.5 * (a + b)) < 0:
            normal = -normal
        pts = a[None, :] + np.linspace(0.14, 0.86, 43)[:, None] * tangent[None, :]
        inside = np.rint(pts + 8 * normal).astype(int); outside = np.rint(pts - 8 * normal).astype(int)
        ok = (inside[:, 0] > 0) & (inside[:, 0] < w) & (inside[:, 1] > 0) & (inside[:, 1] < h) & (outside[:, 0] > 0) & (outside[:, 0] < w) & (outside[:, 1] > 0) & (outside[:, 1] < h)
        if ok.sum() < 18:
            supports.append(0.0)
            continue
        iy, ix = (inside[ok, 1], inside[ok, 0]); oy, ox = (outside[ok, 1], outside[ok, 0])
        diff = l[iy, ix] - l[oy, ox]; supports.append(float(np.mean(diff > 8)))
    nstrong = sum((a > 0.35 for a in supports))
    if nstrong < 3:
        return None
    colored_outside = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        d = b - a; n = np.array([-d[1], d[0]], dtype=float); n /= max(np.linalg.norm(n), 1.0)
        if np.dot(n, center - (a + b) / 2) < 0:
            n = -n
        samples = a[None, :] + np.linspace(0.12, 0.88, 50)[:, None] * d[None, :]
        exterior = np.rint(samples - 12 * n).astype(int)
        valid = (exterior[:, 0] >= 0) & (exterior[:, 0] < w) & (exterior[:, 1] >= 0) & (exterior[:, 1] < h)
        if valid.sum() < 22:
            colored_outside.append(0.0)
            continue
        ext = hsv[exterior[valid, 1], exterior[valid, 0]]
        colored_outside.append(float(np.mean((ext[:, 1] > 40) & (ext[:, 0] < 30))))
    if max(colored_outside) > 0.76 and sum((v > 0.55 for v in colored_outside)) <= 2:
        return None
    return float(100 * smooth + 18 * fraction + 6 * sum(supports) + 10 * nstrong)
def infer_occluded_side_paper(image):
    h, w = image.shape[:2]; hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = np.uint8((hsv[:, :, 2] > 232) & (hsv[:, :, 1] < 70)) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    if n <= 1:
        return None
    candidates = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if not 0.025 * w * h < area < 0.32 * w * h:
            continue
        y, x = np.where(labels == idx)
        if len(x) < 2000:
            continue
        points = np.column_stack((x, y)).astype(np.float32)
        box = order_quad(cv2.boxPoints(cv2.minAreaRect(points)))
        box_area = cv2.contourArea(box.astype(np.float32))
        if not 0.045 * w * h < box_area < 0.42 * w * h:
            continue
        lengths = np.linalg.norm(box - np.roll(box, -1, axis=0), axis=1)
        aspect = max(lengths) / max(min(lengths), 1.0)
        if not 1.15 < aspect < 2.5:
            continue
        coverage = area / max(box_area, 1.0)
        if coverage < 0.3:
            continue
        if box[:, 0].min() < 5 or box[:, 0].max() > w - 6 or box[:, 1].min() < 5 or (box[:, 1].max() > h - 6):
            continue
        candidates.append((area * coverage, box))
    if not candidates:
        return None
    rough = max(candidates, key=lambda item: item[0])[1]; improved = _infer_three_edge_side_paper(image, rough)
    return improved if improved is not None else refine_partial_bottom(image, rough)
def cross2d(a, b):
    return float(a[0] * b[1] - a[1] * b[0])
# L05 기하 / L06 최소제곱
def recover_occluded_corners(image, initial_quad, trials=80):
    q = order_quad(initial_quad).astype(float)
    h, w = image.shape[:2]; lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(lab)[0]
    if detected is None:
        return (q, {'status': 'low_confidence', 'reason': 'no_line_segments', 'observed_edges': 0})
    observed = []
    for i in range(4):
        a, b = (q[i], q[(i + 1) % 4])
        edge = b - a; length = np.linalg.norm(edge); direction = edge / max(length, 1.0)
        normal = np.array([-direction[1], direction[0]]); center = q.mean(axis=0)
        if np.dot(normal, center - (a + b) / 2) < 0:
            normal = -normal
        pool = []
        for seg in detected.reshape(-1, 4):
            u, v = (seg[:2].astype(float), seg[2:].astype(float)); d = v - u; seglen = np.linalg.norm(d)
            if seglen < max(22.0, 0.085 * length):
                continue
            if abs(cross2d(direction, d / max(seglen, 1.0))) > 0.14:
                continue
            mid = (u + v) * 0.5; dist = abs(float(cross2d(direction, mid - a)))
            if dist > max(12.0, 0.055 * length):
                continue
            t = float(np.dot(mid - a, direction) / max(length, 1.0))
            if not -0.13 < t < 1.13:
                continue
            xy = np.rint(mid).astype(int)
            inner = np.rint(mid + 8 * normal).astype(int); outer = np.rint(mid - 8 * normal).astype(int)
            if not all((1 <= z[0] < w - 1 and 1 <= z[1] < h - 1 for z in (xy, inner, outer))):
                continue
            contrast = float(lab[inner[1], inner[0]]) - float(lab[outer[1], outer[0]])
            if contrast < 6:
                continue
            pool.append((seglen * (1 + min(contrast, 35) / 35), u, v))
        pool.sort(key=lambda z: z[0], reverse=True)
        if pool:
            base = (pool[0][1] + pool[0][2]) / 2
            pool = [s for s in pool if abs(float(cross2d(direction, (s[1] + s[2]) / 2 - base))) < 7][:12]
        observed.append(pool)
    support = [len(p) for p in observed]; available = [i for i, p in enumerate(observed) if p]
    if len(available) < 3:
        return (q, {'status': 'low_confidence', 'reason': 'fewer_than_three_visible_edges', 'observed_edges': len(available), 'edge_segment_counts': support})
    def fit_line(items, rng=None):
        if rng is None:
            selected = items
        else:
            weights = np.array([z[0] for z in items], float); weights /= weights.sum()
            indices = rng.choice(len(items), size=max(3, len(items)), replace=True, p=weights)
            selected = [items[j] for j in indices]
        pts = np.array([p for _, u, v in selected for p in (u, v)], float)
        ww = np.array([z[0] for z in selected for _ in range(2)], float)
        center = np.average(pts, axis=0, weights=ww); weighted = (pts - center) * np.sqrt(ww[:, None])
        _, _, vt = np.linalg.svd(weighted, full_matrices=False); direction = vt[0]
        return (center, direction)
    def cross(a, b):
        p, u = a; q0, v = b; det = float(u[0] * v[1] - u[1] * v[0])
        if abs(det) < 0.12:
            return None
        d = q0 - p
        return p + float(d[0] * v[1] - d[1] * v[0]) / det * u
    def solve(rng=None):
        fitted = []
        for i, pool in enumerate(observed):
            if pool:
                fitted.append(fit_line(pool, rng))
            else:
                a, b = (q[i], q[(i + 1) % 4]); fitted.append(((a + b) / 2, (b - a) / np.linalg.norm(b - a)))
        new = []
        for i in range(4):
            point = cross(fitted[(i - 1) % 4], fitted[i])
            if point is None or not np.isfinite(point).all():
                return None
            new.append(point)
        new = np.array(new)
        if not cv2.isContourConvex(new.astype(np.float32)):
            return None
        if new[:, 0].min() < -15 or new[:, 0].max() > w + 15 or new[:, 1].min() < -15 or (new[:, 1].max() > h + 15):
            return None
        edge_lengths = np.linalg.norm(np.roll(new, -1, axis=0) - new, axis=1)
        ratio = max((edge_lengths[0] + edge_lengths[2]) / (edge_lengths[1] + edge_lengths[3]), (edge_lengths[1] + edge_lengths[3]) / (edge_lengths[0] + edge_lengths[2]))
        if not 1.1 < ratio < 2.8:
            return None
        return new
    best = solve()
    if best is None:
        return (q, {'status': 'low_confidence', 'reason': 'invalid_intersection_geometry', 'observed_edges': len(available), 'edge_segment_counts': support})
    rng = np.random.default_rng(2026); boots = []
    for _ in range(trials):
        sample = solve(rng)
        if sample is not None:
            boots.append(sample)
    if len(boots) < max(20, trials // 2):
        return (q, {'status': 'low_confidence', 'reason': 'unstable_line_intersections', 'observed_edges': len(available), 'edge_segment_counts': support, 'valid_bootstrap': len(boots)})
    stack = np.array(boots); displacements = np.linalg.norm(stack - best[None, :, :], axis=2)
    uncertainties = np.percentile(displacements, 95, axis=0)
    missing = [i for i in range(4) if i not in available]
    status = 'estimated' if not missing and max(uncertainties) < 15 else 'low_confidence'
    if missing:
        status = 'estimated_unverified'
    return (best, {'status': status, 'reason': 'line_intersection_with_bootstrap', 'observed_edges': len(available), 'missing_edges': missing, 'edge_segment_counts': support, 'corner_p95_px': np.round(uncertainties, 2).tolist(), 'valid_bootstrap': len(boots), 'note': '미관측 변 위치의 구조적 오차는 bootstrap p95에 포함되지 않습니다'})
def occlusion_sensitivity(image, corners, missing_edges, shift_fracs=(-0.1, -0.06, -0.03, 0.0, 0.03, 0.06, 0.1)):
    q = order_quad(corners).astype(float); h, w = image.shape[:2]; trials = []
    for edge_index in missing_edges:
        i = int(edge_index) % 4
        a, b = (q[i], q[(i + 1) % 4]); direction = b - a; length = np.linalg.norm(direction)
        if length < 10:
            continue
        normal = np.array([-direction[1], direction[0]]) / length
        opposite = (q[(i + 2) % 4] + q[(i + 3) % 4]) / 2
        distance = abs(float(np.dot((a + b) / 2 - opposite, normal)))
        for frac in shift_fracs:
            candidate = q.copy(); candidate[[i, (i + 1) % 4]] += float(frac) * distance * normal
            if not cv2.isContourConvex(candidate.astype(np.float32)):
                continue
            if candidate[:, 0].min() < 0 or candidate[:, 0].max() >= w or candidate[:, 1].min() < 0 or (candidate[:, 1].max() >= h):
                continue
            try:
                warped, _, dimensions = rectify(image, candidate)
                if dimensions[0] <= dimensions[1]:
                    continue
                mask = refine_side_toe_mask(warped, foot_mask(warped)); mm, _ = side_length(mask)
            except (cv2.error, ValueError):
                mm = None
            trials.append({'missing_edge': i, 'shift_fraction': round(float(frac), 3), 'corner_displacement_px': round(abs(float(frac)) * distance, 2), 'length_mm': round(float(mm), 2) if mm is not None else None})
    valid = [x['length_mm'] for x in trials if x['length_mm'] is not None]
    return {'assumed_missing_edge_displacement': '-10% to +10% of image-space distance to opposite edge', 'valid_trial_count': len(valid), 'trial_count': len(trials), 'length_range_mm': [min(valid), max(valid)] if valid else None, 'length_spread_mm': round(max(valid) - min(valid), 2) if valid else None, 'trials': trials, 'warning': '탐지 신뢰구간이 아닌 가정 기반 민감도 분석. 측면 영상은 A4 평면 투영 길이임'}
def corner_error_propagation(image, corners, kind='side', pixel_scenarios=(2.0, 5.0)):
    q = order_quad(corners).astype(np.float64); h, w = image.shape[:2]
    def measure(quad):
        if not cv2.isContourConvex(quad.astype(np.float32)):
            return None
        if quad[:, 0].min() < 1 or quad[:, 0].max() > w - 2 or quad[:, 1].min() < 1 or (quad[:, 1].max() > h - 2):
            return None
        warped, _, dims = rectify(image, quad); mask = foot_mask(warped)
        if kind == 'side':
            mask = refine_side_toe_mask(warped, mask)
            if dims[0] <= dims[1]:
                return None
            value, _ = side_length(mask)
        else:
            value, _ = top_width(mask)    # 가로 사진도 top_width 안에서 돌려서 잼
        return float(value) if value is not None else None
    baseline = measure(q); results = []; directions = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    for delta in pixel_scenarios:
        values = []; failure = 0
        for k in range(4):
            for dx, dy in directions:
                candidate = q.copy()
                candidate[k] += np.array([dx, dy]) * float(delta); value = measure(candidate)
                if value is None:
                    failure += 1
                else:
                    values.append(round(value, 3))
        results.append({'corner_perturbation_px': float(delta), 'attempted': 16, 'valid': len(values), 'failed': failure, 'length_or_width_min_mm': round(min(values), 2) if values else None, 'length_or_width_max_mm': round(max(values), 2) if values else None, 'max_absolute_change_mm': round(max((abs(x - baseline) for x in values)), 2) if values and baseline is not None else None, 'samples_mm': values})
    return {'method': 'single_corner_axis_perturbation_recompute_homography_and_segmentation', 'baseline_mm': round(baseline, 2) if baseline is not None else None, 'coordinate_unit': 'px at resized image (longest side 950px)', 'scenarios': results, 'warning': '±2/±5px 임의 오차 시나리오에 대한 민감도. 실제 코너 오차 상한, 정확도 보장, 95% 신뢰구간이 아님. 발 높이에 의한 시차 및 마스크 자체 오류는 별도.'}
def _infer_three_edge_side_paper(image, rough_box):
    h, w = image.shape[:2]; hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    l = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    gray = cv2.GaussianBlur(np.uint8(l), (5, 5), 0)
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if detected is None:
        return None
    bx0, by0 = rough_box.min(axis=0); bx1, by1 = rough_box.max(axis=0)
    bw, bh = (bx1 - bx0, by1 - by0); groups = {'left': [], 'right': [], 'bottom': []}
    for segment in detected.reshape(-1, 4):
        x0, y0, x1, y1 = [float(v) for v in segment]; length = float(np.hypot(x1 - x0, y1 - y0))
        if length < max(35, 0.13 * min(bw, bh)):
            continue
        mx, my = ((x0 + x1) / 2, (y0 + y1) / 2)
        dx, dy = (x1 - x0, y1 - y0); slope = abs(dy) / max(abs(dx), 1e-05); side = None
        if slope < 0.4 and by0 + 0.6 * bh < my < by1 + 32 and (bx0 - 30 < mx < bx1 + 75):
            side, offset = ('bottom', (0, -9))
        elif slope > 3 and by0 + 0.17 * bh < my < by1 + 35:
            if bx0 - 28 < mx < bx0 + 0.2 * bw:
                side, offset = ('left', (9, 0))
            elif bx1 - 0.1 * bw < mx < bx1 + 85:
                side, offset = ('right', (-9, 0))
        if side is None:
            continue
        samples = np.linspace(0.16, 0.84, 7); px = x0 + samples * dx; py = y0 + samples * dy
        ix = np.rint(px + offset[0]).astype(int); iy = np.rint(py + offset[1]).astype(int)
        ox = np.rint(px - offset[0]).astype(int); oy = np.rint(py - offset[1]).astype(int)
        good = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (ox >= 0) & (ox < w) & (oy >= 0) & (oy < h)
        if good.sum() < 5:
            continue
        contrast = l[iy[good], ix[good]] - l[oy[good], ox[good]]; score = float(np.mean(contrast > 12))
        if score < 0.43:
            continue
        groups[side].append((length * score, segment.astype(float), length))
    if any((not groups[k] for k in groups)):
        return None
    def fit_edge(items, axis):
        items.sort(key=lambda a: a[0], reverse=True); base = items[0][1]
        bx0_, by0_, bx1_, by1_ = base; base_angle = np.arctan2(by1_ - by0_, bx1_ - bx0_); rows = []; ws = []
        for score, seg, leng in items:
            x0, y0, x1, y1 = seg; angle = np.arctan2(y1 - y0, x1 - x0)
            if abs(np.sin(angle - base_angle)) > 0.18:
                continue
            if axis == 'bottom':
                delta = abs((y0 + y1) / 2 - (by0_ + by1_) / 2)
                if delta > 40:
                    continue
                rows.extend([(x0, y0), (x1, y1)])
            else:
                delta = abs((x0 + x1) / 2 - (bx0_ + bx1_) / 2)
                if delta > 35:
                    continue
                rows.extend([(y0, x0), (y1, x1)])
            ws.extend([max(leng, 1), max(leng, 1)])
        if len(rows) < 2:
            return None
        rows = np.array(rows)
        X = np.column_stack([rows[:, 0], np.ones(len(rows))]); sw = np.sqrt(np.asarray(ws))
        return np.linalg.lstsq(X * sw[:, None], rows[:, 1] * sw, rcond=None)[0]
    bottom = fit_edge(groups['bottom'], 'bottom')
    left = fit_edge(groups['left'], 'vertical'); right = fit_edge(groups['right'], 'vertical')
    if any((v is None for v in (bottom, left, right))):
        return None
    def bottom_cross(vertical):
        denom = 1.0 - bottom[0] * vertical[0]
        if abs(denom) < 0.3:
            return None
        y = (bottom[0] * vertical[1] + bottom[1]) / denom
        return np.array([vertical[0] * y + vertical[1], y])
    bl = bottom_cross(left); br = bottom_cross(right)
    if bl is None or br is None:
        return None
    top_y = float(by0); tl = np.array([left[0] * top_y + left[1], top_y])
    tr = np.array([right[0] * top_y + right[1], top_y]); q = order_quad(np.array([tl, tr, br, bl]))
    if not np.isfinite(q).all():
        return None
    if q[:, 0].min() <= 8 or q[:, 0].max() >= w - 8 or q[:, 1].min() <= 8 or (q[:, 1].max() >= h - 8):
        return None
    area = cv2.contourArea(q.astype(np.float32)) / (h * w)
    if not 0.055 < area < 0.4 or not cv2.isContourConvex(q.astype(np.float32)):
        return None
    top_segments = []
    for seg in detected.reshape(-1, 4):
        x0, y0, x1, y1 = [float(t) for t in seg]; length = float(np.hypot(x1 - x0, y1 - y0))
        if length < 17 or abs(y1 - y0) > 0.23 * abs(x1 - x0):
            continue
        mx, my = ((x0 + x1) / 2, (y0 + y1) / 2)
        if not (bx0 + 0.08 * bw < mx < bx1 - 0.17 * bw and by0 - 12 < my < by0 + 0.27 * bh):
            continue
        t = np.linspace(0.15, 0.85, 11); xs = np.rint(x0 + t * (x1 - x0)).astype(int)
        ys = np.rint(y0 + t * (y1 - y0)).astype(int); ok = (xs > 8) & (xs < w - 9) & (ys > 8) & (ys < h - 9)
        if ok.sum() < 8:
            continue
        contrast = l[ys[ok] + 7, xs[ok]].astype(float) - l[ys[ok] - 7, xs[ok]].astype(float)
        if np.median(contrast) < 8 or np.mean(contrast > 10) < 0.5:
            continue
        top_segments.append((length, (x0, y0), (x1, y1)))
    if len(top_segments) >= 2 and sum((z[0] for z in top_segments)) > 0.15 * bw:
        top_segments.sort(key=lambda item: item[0], reverse=True)
        pts = np.array([p for _, a, b in top_segments for p in (a, b)], float)
        X = np.column_stack([pts[:, 0], np.ones(len(pts))])
        slope, intercept = np.linalg.lstsq(X, pts[:, 1], rcond=None)[0]
        residual = np.abs(pts[:, 1] - (slope * pts[:, 0] + intercept))
        if abs(slope) < 0.2 and np.median(residual) < 3.5:
            def meet(side):
                a, b = side; d = b - a; denom = d[1] - slope * d[0]
                if abs(denom) < 0.15:
                    return None
                t = (slope * a[0] + intercept - a[1]) / denom
                return a + t * d
            tl = meet((q[3], q[0])); tr = meet((q[2], q[1]))
            if tl is not None and tr is not None:
                candidate = q.copy(); candidate[0], candidate[1] = (tl, tr)
                if np.isfinite(candidate).all() and np.linalg.norm(candidate[0] - q[0]) < 55 and (np.linalg.norm(candidate[1] - q[1]) < 55) and (7 < candidate[:, 0].min()) and (candidate[:, 0].max() < w - 7) and (7 < candidate[:, 1].min()) and (candidate[:, 1].max() < h - 7) and cv2.isContourConvex(candidate.astype(np.float32)):
                    q = candidate
    return q
def refine_partial_bottom(image, quad):
    q = order_quad(quad).copy(); h, w = image.shape[:2]; gray = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if segments is None:
        return q
    top = q[1] - q[0]; width = max(np.linalg.norm(top), 1.0)
    pts = []; weights = []; low = min(q[3, 1], q[2, 1]) - 35; high = max(q[3, 1], q[2, 1]) + 13
    for seg in segments.reshape(-1, 4):
        x0, y0, x1, y1 = seg.astype(float); length = float(np.hypot(x1 - x0, y1 - y0))
        if length < 0.16 * width:
            continue
        mx, my = ((x0 + x1) / 2, (y0 + y1) / 2)
        if not (low <= my <= high and q[:, 0].min() - 25 < mx < q[:, 0].max() + 20):
            continue
        direction = np.array([x1 - x0, y1 - y0]) / length
        cross = float(top[0] / width * direction[1] - top[1] / width * direction[0])
        if abs(cross) > 0.12:
            continue
        if abs(y0 + (q[3, 0] - x0) * (y1 - y0) / (x1 - x0 if abs(x1 - x0) > 1e-05 else 1e-05) - q[3, 1]) > 18:
            continue
        t = np.linspace(0.12, 0.88, 13); xs = np.rint(x0 + t * (x1 - x0)).astype(int)
        ys = np.rint(y0 + t * (y1 - y0)).astype(int); ok = (xs > 6) & (xs < w - 7) & (ys > 8) & (ys < h - 9)
        if ok.sum() < 9:
            continue
        diff = gray[ys[ok] - 6, xs[ok]].astype(float) - gray[ys[ok] + 6, xs[ok]].astype(float)
        if np.mean(diff > 9) < 0.42:
            continue
        pts.extend([(x0, y0), (x1, y1)]); weights.extend([length, length])
    if len(pts) < 2:
        return q
    pts = np.asarray(pts, float)
    weights = np.asarray(weights, float); A = np.column_stack([pts[:, 0], np.ones(len(pts))])
    ws = np.sqrt(weights); slope, intercept = np.linalg.lstsq(A * ws[:, None], pts[:, 1] * ws, rcond=None)[0]
    if abs(slope) > 0.25:
        return q
    for idx in (3, 2):
        a, b = (q[0], q[3]) if idx == 3 else (q[1], q[2]); v = b - a; denom = v[1] - slope * v[0]
        if abs(denom) < 0.1:
            return q
        t = (slope * a[0] + intercept - a[1]) / denom; cross = a + t * v
        if not np.isfinite(cross).all() or np.linalg.norm(cross - q[idx]) > 65:
            return q
        q[idx] = cross
    if not cv2.isContourConvex(q.astype(np.float32)):
        return order_quad(quad)
    return q
# L02 직선 검출 / L05 기하 / L06 회귀
def recover_bottom_paper_edge(image, corners):
    q = order_quad(corners).astype(float)
    h, w = image.shape[:2]; light = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(light)[0]
    if segments is None:
        return (q, None)
    long_edge = q[1] - q[0]; width = float(np.linalg.norm(long_edge))
    if width < 70:
        return (q, None)
    direction = long_edge / width
    search_radius = max(22.0, 0.13 * np.linalg.norm(q[3] - q[0])); candidates = []
    for raw in segments.reshape(-1, 4):
        a, b = (raw[:2].astype(float), raw[2:].astype(float))
        if a[0] > b[0]:
            a, b = (b, a)
        vector = b - a; length = float(np.linalg.norm(vector))
        if length < max(38.0, 0.12 * width):
            continue
        axis = vector / length
        if abs(float(direction[0] * axis[1] - direction[1] * axis[0])) > 0.19 or axis[0] < 0.7:
            continue
        slope = vector[1] / max(vector[0], 1e-06)
        at_left = a[1] + slope * (q[3, 0] - a[0]); anchor_error = abs(at_left - q[3, 1])
        if anchor_error > search_radius:
            continue
        if a[0] > q[3, 0] + 0.86 * width or b[0] < q[3, 0] + 0.14 * width:
            continue
        if a[0] < q[3, 0] - 0.2 * width or b[0] > q[2, 0] + 0.16 * width:
            continue
        t = np.linspace(0.14, 0.86, 19)
        xs = np.rint(a[0] + t * vector[0]).astype(int); ys = np.rint(a[1] + t * vector[1]).astype(int)
        inside = (xs > 10) & (xs < w - 11) & (ys > 10) & (ys < h - 11)
        if inside.sum() < 12:
            continue
        diff = light[ys[inside] - 7, xs[inside]].astype(float) - light[ys[inside] + 7, xs[inside]].astype(float)
        positive = float(np.mean(diff > 9)); contrast = float(np.median(diff))
        if positive < 0.65 or contrast < 10:
            continue
        score = length / width * (0.7 + min(contrast, 50) / 150) * (0.8 + 0.2 * positive) - 0.1 * anchor_error / search_radius
        candidates.append((score, a, b, length, contrast))
    if not candidates:
        return (q, None)
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, a, b, length, contrast = candidates[0]; anchor_slope = (b[1] - a[1]) / max(b[0] - a[0], 1e-06)
    anchor_at_left = a[1] + anchor_slope * (q[3, 0] - a[0]); points = []; weights = []; observed = []
    for _, x0, x1, seg_length, _ in candidates:
        slope = (x1[1] - x0[1]) / max(x1[0] - x0[0], 1e-06); yleft = x0[1] + slope * (q[3, 0] - x0[0])
        if abs(yleft - anchor_at_left) > 9 or abs(slope - anchor_slope) > 0.07:
            continue
        points.extend([x0, x1])
        weights.extend([seg_length, seg_length]); observed.append([x0.tolist(), x1.tolist()])
    pts = np.asarray(points, float)
    if len(pts) < 2:
        return (q, None)
    coef = np.polyfit(pts[:, 0], pts[:, 1], 1, w=np.sqrt(weights))
    line_a = np.array([float(pts[:, 0].min()), float(np.polyval(coef, pts[:, 0].min()))])
    line_b = np.array([float(pts[:, 0].max()), float(np.polyval(coef, pts[:, 0].max()))])
    def cross_line(u, v, a, b):
        d = v - u; e = b - a; det = d[0] * e[1] - d[1] * e[0]
        if abs(det) < 1e-06:
            return None
        delta = a - u; t = (delta[0] * e[1] - delta[1] * e[0]) / det
        return u + t * d
    left = cross_line(q[0], q[3], line_a, line_b); right = cross_line(q[1], q[2], line_a, line_b)
    if left is None or right is None:
        return (q, None)
    updated = q.copy(); updated[3], updated[2] = (left, right)
    if not np.isfinite(updated).all() or np.linalg.norm(left - q[3]) > search_radius or np.linalg.norm(right - q[2]) > 0.26 * width or (updated[:, 0].min() < 5) or (updated[:, 0].max() > w - 5) or (updated[:, 1].min() < 5) or (updated[:, 1].max() > h - 5) or (not cv2.isContourConvex(updated.astype(np.float32))):
        return (q, None)
    if max(np.linalg.norm(left - q[3]), np.linalg.norm(right - q[2])) < 3:
        return (q, None)
    evidence = {'method': 'automatic_lsd_bottom_line_fit', 'visible_segment_xy': [line_a.round(1).tolist(), line_b.round(1).tolist()], 'observed_segments': observed, 'old_bottom_right': q[2].round(1).tolist(), 'new_bottom_right': right.round(1).tolist(), 'contrast_Lab': round(contrast, 1), 'extrapolated_hidden_corner': bool(right[0] > pts[:, 0].max() + 12)}
    return (updated, evidence)
def side_view_quality(mask):
    h, w = mask.shape; top = np.count_nonzero(mask[:max(5, int(0.035 * h)), :]); foot = np.count_nonzero(mask)
    if foot == 0:
        return (False, 'insufficient_visible_foot')
    if top < 0.002 * w * h:
        return (False, 'side_view_angle_unverified_top_down_or_cropped')
    return (True, 'side_profile_verified')
# L02 윤곽선 / L05 수직 투영
def side_endpoints(mask, return_info=False):
    """Actual side-silhouette endpoints; skip a cropped ankle only when supported.
    Capture rule (integration): if exactly one end touches the A4 border at foot level,
    that end is the heel placed on the A4 edge and the edge itself is the endpoint."""
    h, w = mask.shape
    roi = np.zeros_like(mask)
    roi[int(.30 * h):int(.91 * h)] = mask[int(.30 * h):int(.91 * h)]
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 50 or cv2.contourArea(contour.reshape(-1, 1, 2)) < .045 * w * h:
        return None

    left_x, right_x = int(contour[:, 0].min()), int(contour[:, 0].max())
    mode = 'outer_contour_left_right_perpendicular_to_a4'
    heel_edge_x = None
    if left_x <= 3 or right_x >= w - 4:
        # A leg that continues beyond the photograph can touch an x-border,
        # although the heel and the toe can still be visible on lower rows.
        # Try removing the *upper* ankle part, not the actual foot endpoints.
        yy = contour[:, 1]
        y_floor = int(np.max(yy))
        y_cut = max(int(.30 * h) + 8, int(np.min(yy) + .30 * (y_floor - np.min(yy))))
        lower = contour[(yy >= y_cut + 4) & (yy < int(.91 * h) - 4)]
        recovered = len(lower) >= 80
        if recovered:
            lower_left, lower_right = int(lower[:, 0].min()), int(lower[:, 0].max())
            recovered = not (lower_left <= 3 or lower_right >= w - 4) and \
                lower_right - lower_left >= .76 * (right_x - left_x)
        if recovered:
            # Reject a new end that exists only because the ankle ROI was cut.
            for x in (lower_left, lower_right):
                near = lower[np.abs(lower[:, 0] - x) <= 3]
                if len(near) < 3 or np.median(near[:, 1]) <= y_cut + 9:
                    recovered = False
        if recovered:
            contour = lower
            left_x, right_x = lower_left, lower_right
            mode = 'lower_foot_silhouette_excluding_cropped_ankle'
        else:
            # Capture rule: the heel is placed exactly on a short A4 edge.
            # If ONLY ONE end touches the rectified A4 border at foot level,
            # that end is the heel and the A4 edge itself is the endpoint.
            # Both ends on the border (e.g. a toe cropped off the paper) -> no measurement.
            foot_rows = (yy >= y_cut + 4) & (yy < int(.91 * h) - 4)
            touch_left = bool(np.any(foot_rows & (contour[:, 0] <= 3)))
            touch_right = bool(np.any(foot_rows & (contour[:, 0] >= w - 4)))
            if touch_left == touch_right:
                return None
            inner = contour[foot_rows & (contour[:, 0] > 3) & (contour[:, 0] < w - 4)]
            if len(inner) < 80:
                return None
            if touch_left:
                heel_edge_x, left_x, right_x = 0, 0, int(inner[:, 0].max())
                if right_x >= w - 4:
                    return None
            else:
                heel_edge_x, left_x, right_x = w - 1, int(inner[:, 0].min()), w - 1
                if left_x <= 3:
                    return None
            contour = contour[foot_rows]
            mode = 'heel_on_a4_edge_rule'

    if right_x - left_x < 50:
        return None
    ends = []
    for x in (left_x, right_x):
        if x == heel_edge_x:
            # Heel = A4 edge (capture rule): y = median of the foot contour on that border.
            border = contour[(contour[:, 0] <= 3) if x == 0 else (contour[:, 0] >= w - 4)]
            ends.append((int(x), int(np.median(border[:, 1]))))
            continue
        nearby = contour[np.abs(contour[:, 0] - x) <= 2]
        exact = nearby[nearby[:, 0] == x]
        if len(exact) == 0:
            return None
        centre_y = float(np.median(nearby[:, 1]))
        pt = exact[np.argmin(np.abs(exact[:, 1] - centre_y))]
        ends.append((int(pt[0]), int(pt[1])))
    left, right = ends
    info = {'method': mode, 'left_xy': list(left), 'right_xy': list(right),
            'heel_on_a4_edge': heel_edge_x is not None,
            'a4_reference': 'rectified_bottom_long_edge',
            'projection_x': [left_x, right_x], 'projected_distance_px': right_x - left_x,
            'note': 'A4 평면 투영 길이. 이미지 경계에서 잘린 발끝은 복원하지 않음'}
    return ((left, right), info) if return_info else (left, right)

def detect_paper(image):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise DetectionFailure('색상 이미지가 필요합니다')
    candidates = []; p = detect_a4(image, max_lines=16)
    if p is not None:
        candidates.append((p.corners, 'line_intersections'))
    candidates += [(q, 'contour') for q in _candidate_contours(image)]; valid = []
    for q, source in candidates:
        score = _paper_proof(image, q)
        if score is not None:
            valid.append((score, q, source))
    if not valid:
        raise DetectionFailure('A4의 독립된 네 경계를 확인할 수 없습니다. 발이 종이를 가려도 되지만 최소한 3개 테두리의 증거가 필요합니다.')
    score, q, source = max(valid, key=lambda x: x[0]); result = refine_quad(image, q)
    if result.accepted and _paper_proof(image, result.corners) is not None:
        q = result.corners
    return (order_quad(q), {'score': round(score, 2), 'method': source, 'refined': bool(result.accepted), 'refinement': result.reason})
# ---------------------------------------------------------------------------------------------
# A4 검출 교체: 아래 detect_paper가 위의 원래 detect_paper를 대신합니다.
# A4 검출은 a4_detect/ 폴더의 코드(FootFusion a4_core)를 쓰고, 돌려주는 형식은 원래와 같습니다.
# 원래 검출로 되돌리려면 아래 detect_paper 정의를 지우면 됩니다(원래 함수는 detect_paper_legacy).
detect_paper_legacy = detect_paper
_A4_DETECT = None
def _a4_detect():
    global _A4_DETECT
    if _A4_DETECT is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location('footframe_a4_detect', ROOT / 'a4_detect' / 'a4_detect.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        _A4_DETECT = module
    return _A4_DETECT
def detect_paper(image):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise DetectionFailure('색상 이미지가 필요합니다')
    # 이 프로그램은 위 사진에서만 A4를 찾으므로 view='top'으로 검출합니다.
    r = _a4_detect().find_a4(image, view='top')
    if not r['found'] or not r['passed']:
        raise DetectionFailure(f"A4를 확인하지 못했습니다 ({r.get('reason')}).")
    score = r.get('score')
    q = np.asarray(r['corners'], dtype=np.float64)
    return (order_quad(q), {'score': round(float(score), 2) if score is not None else 1.0, 'method': f"a4_detect:{r.get('route')}",
                            'refined': False, 'refinement': str(r.get('reason')), 'geometry': r.get('geometry')})
# L05 Homography
def rectify(image, quad, px_per_mm=2.0):
    q = order_quad(quad).astype(np.float32); lens = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    horizontal = float((lens[0] + lens[2]) / 2); vertical = float((lens[1] + lens[3]) / 2)
    if horizontal >= vertical:
        dimensions = (297.0, 210.0)
    else:
        dimensions = (210.0, 297.0)
    pw, ph = dimensions; W, H = (int(round(pw * px_per_mm)), int(round(ph * px_per_mm)))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    Hmat = cv2.getPerspectiveTransform(q, dst)
    return (cv2.warpPerspective(image, Hmat, (W, H)), Hmat, dimensions)
@dataclass
class FrameAnalysis:
    view_id: str; kind: str; accepted: bool; mm: float | None; reason: str; corner_score: float | None
    refined: bool; paper_corners: list | None; mask_pixels: int; image: np.ndarray | None = None
    measurement_class: str = 'verified_plane'; endpoint_info: dict | None = None
    top_length_mm: float | None = None; top_length_info: dict | None = None
    a4_outline_mask: str | None = None      # 위 사진 발 윤곽 PNG 파일 이름 (3D 점군 정리용)
    def json(self):
        d = asdict(self); d.pop('image', None)
        return d
# L02 Morphology / L03 HSV·Lab
def foot_mask(rect):
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV); lab = cv2.cvtColor(rect, cv2.COLOR_BGR2LAB)
    skin = (hsv[:, :, 0] < 30) & (hsv[:, :, 1] > 24) & (hsv[:, :, 2] > 33) & (lab[:, :, 1] > 122)
    m = np.uint8(skin) * 255; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, idx, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros_like(m)
    which = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[which, cv2.CC_STAT_AREA] < 0.045 * m.size:
        return np.zeros_like(m)
    mm = np.uint8(idx == which) * 255; mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    return mm
def refine_side_toe_mask(rect, original_mask):
    if np.count_nonzero(original_mask) < 100:
        return original_mask
    lab = cv2.cvtColor(rect, cv2.COLOR_BGR2LAB); hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    nearby = cv2.dilate(original_mask, np.ones((51, 51), np.uint8)) > 0
    shadow_skin = (lab[:, :, 1] >= 133) & (lab[:, :, 2] >= 120) & (hsv[:, :, 1] >= 18)
    h, w = original_mask.shape; top_points = np.where(original_mask[:int(0.21 * h)] > 0)[1]
    toe_left = len(top_points) < 100 or np.median(top_points) > w * 0.5; forefoot = np.zeros((h, w), bool)
    if toe_left:
        forefoot[:, :int(w * 0.43)] = True
    else:
        forefoot[:, int(w * 0.57):] = True
    candidate = np.uint8((original_mask > 0) | nearby & shadow_skin & forefoot) * 255
    n, idx, stats, _ = cv2.connectedComponentsWithStats(candidate)
    if n <= 1:
        return original_mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])); expanded = np.uint8(idx == largest) * 255
    expanded = cv2.morphologyEx(expanded, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    initial = int(np.count_nonzero(original_mask))
    if np.count_nonzero(expanded) > 1.3 * initial:
        return original_mask
    return expanded
# L02 영상 분할 / L05 좌표
# 폭을 찾는 구간: 발끝에서 뒤꿈치 쪽으로 '보이는 발 길이'의 15~45%.
# (예전: A4 위쪽 14~40% 고정 -> 발이 짧을수록 발끝 가까운 곳만 보게 되어 폭이 작게 나왔음)
WIDTH_BAND_FROM_TOE = (0.15, 0.45)


def _heel_end(m, tolerance_frac=0.05):
    """긴 변이 세로인 위 사진 마스크에서 A4 짧은 변에 붙은 끝('top'/'bottom')과 발 성분을 돌려줌.
    top_length()와 같은 규칙: 정확히 한쪽 끝만 종이 끝에서 5% 이내여야 그쪽을 뒤꿈치로 봄."""
    H = m.shape[0]
    clean = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    if n <= 1:
        return None, None
    comp = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    rows = np.flatnonzero(comp.any(axis=1))
    gap_top, gap_bottom = int(rows[0]), H - 1 - int(rows[-1])
    tol = int(round(tolerance_frac * H))
    if (gap_top <= tol) != (gap_bottom <= tol):
        return ('top' if gap_top <= tol else 'bottom'), comp
    return None, comp


def top_view_up(mask):
    """위 사진 마스크를 'A4 긴 변 세로 + 발끝 위쪽'으로 돌림 (가로·거꾸로 찍은 사진도 같은 방식으로 측정).

    돌려줌: (mask_up, to_rect, info). to_rect(x, y)는 mask_up 좌표를 원래 펴진(rectified) 마스크 좌표로 되돌림.
    뒤꿈치 쪽을 정할 수 없으면 mask_up 이 None.
    """
    h, w = mask.shape
    rotated = w > h                       # 종이가 가로로 찍힘 -> 시계 방향 90도
    m = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE) if rotated else mask
    H, W = m.shape
    end, comp = _heel_end(m)
    if end is None and comp is not None and rotated:
        # 가로 사진은 방향을 꼭 알아야 하므로, 두 끝 간격이 확실히 다르면 가까운 쪽을 뒤꿈치로 봄
        rows = np.flatnonzero(comp.any(axis=1))
        gap_top, gap_bottom = int(rows[0]), H - 1 - int(rows[-1])
        if abs(gap_top - gap_bottom) > 0.02 * H:
            end = 'top' if gap_top < gap_bottom else 'bottom'
    if end is None:
        if rotated:
            return None, None, {'reason': 'heel_end_ambiguous_landscape'}
        end = 'bottom'                    # 세로 사진: 기존 가정(발끝 위쪽) 그대로
    flip = end == 'top'                   # 뒤꿈치가 위쪽 -> 180도 돌려 발끝을 위로
    if flip:
        m = cv2.rotate(m, cv2.ROTATE_180)

    def to_rect(x, y):
        if flip:
            x, y = W - 1 - x, H - 1 - y
        if rotated:
            x, y = y, h - 1 - x
        return int(x), int(y)
    return m, to_rect, {'rotated_90_for_measurement': rotated, 'flipped_180_for_measurement': flip}


def a4_outline_mask(mask, quad):
    """3D 점군 정리(run_all.py -> outline_cleanup.py)에 쓰는 위 사진 발 윤곽.

    1 px = 1 mm, 크기 (210, 297). x = 뒤꿈치 쪽 A4 짧은 변에서의 거리, y = Z가 위인 오른손 좌표
    (3D A4 좌표에서 뒤꿈치 변을 x = -148.5 쪽에 두었을 때와 같은 방향). 뒤꿈치 쪽을 정할 수 없으면 None.
    """
    up, _, _ = top_view_up(mask)
    if up is None or up.shape != (594, 420):
        return None
    u = cv2.resize(up, (210, 297), interpolation=cv2.INTER_AREA) > 127   # 발끝 위, 1 mm/px
    canon = np.ascontiguousarray(u[::-1, ::-1].T)                         # [y, x], x는 뒤꿈치에서 0
    q = order_quad(quad)
    x, y = q[:, 0], q[:, 1]
    if float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) < 0:
        canon = canon[::-1, :]            # 꼭짓점 순서가 반시계면 펴진 사진이 거울상 -> 되돌림
    return np.uint8(canon) * 255


# L02 Contour / L05 orthogonal projection: forefoot left/right extrema, same principle as side length.
def top_endpoints(mask, return_info=False):
    """Find both real forefoot boundary points on the SAME row across the foot.

    Unlike independent left/right extrema, joining these two points is
    parallel to the A4 short edge, without changing the measured coordinate
    system or introducing artificial points outside the foot mask.
    The mask is turned toes-up first (top_view_up), and the search band follows the
    foot: WIDTH_BAND_FROM_TOE of the visible foot length behind the toe tip.
    Returned points are in the rectified mask's own coordinates.
    """
    oriented, to_rect, orient = top_view_up(mask)
    if oriented is None:
        return None
    mask = oriented
    h, w = mask.shape
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    if n <= 1:
        return None
    foot_rows = np.flatnonzero((labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).any(axis=1))
    toe_y, foot_px = int(foot_rows[0]), int(foot_rows[-1] - foot_rows[0])
    if foot_px < 100:
        return None
    y0 = toe_y + int(round(WIDTH_BAND_FROM_TOE[0] * foot_px))
    y1 = toe_y + int(round(WIDTH_BAND_FROM_TOE[1] * foot_px))
    roi = np.zeros_like(mask)
    roi[y0:y1] = mask[y0:y1]
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 50:
        return None
    # Ignore disconnected skin, noise or background components.
    forefoot = np.zeros_like(roi)
    cv2.drawContours(forefoot, [contour], -1, 255, thickness=-1)
    rows = []
    for y in range(y0, y1):
        xx = np.flatnonzero(forefoot[y] > 0)
        if len(xx) >= .20 * w and xx[0] >= 3 and xx[-1] <= w-4:
            rows.append((int(xx[-1] - xx[0]), int(y), int(xx[0]), int(xx[-1])))
    if len(rows) < 30:
        return None
    # Only the forefoot band behind the toe: do not choose a wide ankle row.
    # Widest horizontal chord in the forefoot, not two unrelated extrema.
    # Ties choose the row closest to the centre of the eligible rows.
    center_y = float(np.median([row[1] for row in rows]))
    width_px, y, lx, rx = max(rows, key=lambda row: (row[0], -abs(row[1] - center_y)))
    if width_px < 70:
        return None
    left, right = to_rect(lx, y), to_rect(rx, y)
    info = {'method': 'forefoot_same_row_horizontal_contour_width',
            'left_xy': list(left), 'right_xy': list(right),
            'a4_reference': 'rectified_short_edge_direction',
            'projection_x': [lx, rx], 'projected_distance_px': width_px,
            'same_row_y': y, 'row_frame': 'toes_up_mask',
            'band_from_toe': list(WIDTH_BAND_FROM_TOE),
            'row_mm_behind_toe': round((y - toe_y) / 2.0, 1), **orient}
    return (left, right, info) if return_info else (left, right)


def top_width(mask, px_per_mm=2.0):
    endpoints = top_endpoints(mask, return_info=True)
    if endpoints is None:
        return None, 'forefoot_contour_not_separable'
    width = endpoints[2]['projected_distance_px']/px_per_mm
    if not 35 <= width <= 165:
        return None, 'width_out_of_physical_range'
    return float(width), 'forefoot_horizontal_same_row_contour_width'

def top_length(mask):
    """A4 short heel edge to most anterior visible toe, along the long axis."""
    h, w = mask.shape
    # Work with the long A4 axis vertical, regardless of photo orientation.
    rotated = w > h
    m = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE) if rotated else mask
    H, W = m.shape
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None, {'reason': 'foot_mask_empty'}
    component = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    yy, xx = np.where(component)
    if len(yy) < .045 * H * W or np.ptp(yy) < .30 * H:
        return None, {'reason': 'foot_contour_too_small'}
    # The heel is assumed flush with a short A4 edge. Permit a small gap
    # caused by imperfect skin segmentation, but never guess an ambiguous edge.
    lo, hi = int(yy.min()), int(yy.max())
    gap_top, gap_bottom = lo, H - 1 - hi
    tolerance = int(round(.05 * H))
    if (gap_top <= tolerance) == (gap_bottom <= tolerance):
        return None, {'reason': 'heel_edge_ambiguous_or_toe_cropped'}
    heel_y, toe_y = (0, hi) if gap_top <= tolerance else (H - 1, lo)
    length = abs(toe_y - heel_y) * 297.0 / (H - 1)
    if not 120 <= length <= 297:
        return None, {'reason': 'length_out_of_physical_range'}
    toe_x = int(np.median(xx[yy == toe_y]))
    heel_rows = yy <= lo + 8 if heel_y == 0 else yy >= hi - 8
    heel_x = int(np.median(xx[heel_rows]))
    def original(x, y):
        return [int(y), int(h - 1 - x)] if rotated else [int(x), int(y)]
    return round(length, 2), {'method': 'top_a4_heel_edge_to_toe',
        'heel_xy': original(heel_x, heel_y), 'toe_xy': original(toe_x, toe_y),
        'heel_contact_assumed': True, 'heel_contact_verified': False,
        'long_axis': 'x' if rotated else 'y', 'length_mm': round(length, 2)}

def side_length(mask, px_per_mm=2.0):
    h, w = mask.shape; endpoints = side_endpoints(mask)
    if endpoints is None:
        return (None, 'side_contour_unverified_or_cropped_endpoint')
    (left, _), (right, _) = endpoints; length = abs(right - left) / px_per_mm
    if not 120 <= length <= 335:
        return (None, 'length_out_of_physical_range')
    return (length, 'outer_contour_a4_orthogonal_projected_length')
def analyze_frame(bgr, kind, view_id, debug_callback=None, validate=False):
    if kind not in ('top', 'side'):
        raise ValueError('kind must be top or side')
    im = resize_image(bgr)
    if debug_callback is not None:
        debug_callback(view_id, kind, 'resized', im, None, None, None)
    if kind == 'side':
        # Side photos are reserved for independent YOLO arch inference.
        return FrameAnalysis(view_id, kind, False, None, 'arch_only_no_a4_measurement',
                             None, False, None, 0, im, 'arch_only')
    try:
        quad, info = detect_paper(im)
        if kind == 'side':
            corrected, edge_evidence = recover_bottom_paper_edge(im, quad)
            if edge_evidence is not None:
                quad = corrected
                info = {**info, 'bottom_edge_recovery': edge_evidence, 'method': info['method'] + '+visible_bottom_edge'}
        if debug_callback is not None:
            debug_callback(view_id, kind, 'paper', im, quad, None, None)
        rect, hom, dim = rectify(im, quad)
        if debug_callback is not None:
            debug_callback(view_id, kind, 'rectified', im, quad, rect, None)
        mask = foot_mask(rect)
        if kind == 'side':
            mask = refine_side_toe_mask(rect, mask)
        if debug_callback is not None:
            debug_callback(view_id, kind, 'mask', im, quad, rect, mask)
        if kind == 'top':
            # 가로로 찍힌 사진도 top_width 안에서 발끝이 위로 오게 돌려서 잼 (예전: 가로면 거절)
            mm, reason = top_width(mask)
        elif dim[0] <= dim[1]:
            mm, reason = (None, 'paper_orientation_not_suitable_for_side')
        else:
            side_ok, side_reason = side_view_quality(mask); mm, reason = side_length(mask)
            if not side_ok and mm is not None:
                reason = 'top_oblique_paper_plane_projection'
        if kind == 'side' and reason == 'top_oblique_paper_plane_projection':
            pass
        cls = 'top_oblique_verified_paper' if reason == 'top_oblique_paper_plane_projection' else 'verified_plane'
        if 'bottom_edge_recovery' in info:
            cls = 'extrapolated_bottom_edge_provisional'
            if validate:
                info['occlusion_sensitivity'] = occlusion_sensitivity(im, quad, [2])
        if mm is not None and kind == 'side':
            _, details = side_endpoints(mask, return_info=True)
        elif mm is not None and kind == 'top':
            top_points = top_endpoints(mask, return_info=True)
            details = top_points[2] if top_points else None
        else:
            details = {'failure_stage': reason, 'note': '측정 불가 사유: 원본 발 윤곽/프레임 경계 확인 필요'} if mm is None else None
        if 'occlusion_sensitivity' in info:
            details = {**(details or {}), 'a4_uncertainty': info['occlusion_sensitivity']}
        overlay = draw_paper(im, quad, status='BOTTOM CORNER EXTRAPOLATED' if 'bottom_edge_recovery' in info else 'TOP-OBLIQUE PLANAR PROJECTION' if cls == 'top_oblique_verified_paper' else None)
        if 'bottom_edge_recovery' in info:
            segment = info['bottom_edge_recovery']['visible_segment_xy']
            a, b = [np.asarray(v, float) for v in segment]
            cv2.line(overlay, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (255, 90, 0), 4, cv2.LINE_AA)
            cv2.line(overlay, tuple(np.rint(b).astype(int)), tuple(np.rint(quad[2]).astype(int)), (255, 40, 190), 2, cv2.LINE_AA)
        accepted = mm is not None and cls != 'extrapolated_bottom_edge_provisional'
        top_mm, top_info = top_length(mask) if kind == 'top' else (None, None)
        return FrameAnalysis(view_id, kind, accepted, round(mm, 2) if mm is not None else None, reason, info['score'], info['refined'], quad.round(1).tolist(), int(np.count_nonzero(mask)), overlay, cls, details, top_mm, top_info)
    except (DetectionFailure, cv2.error, ValueError) as exc:
        if kind == 'side' and isinstance(exc, DetectionFailure):
            partial = infer_occluded_side_paper(im); partial_uncertainty = None
            if partial is not None:
                partial, partial_uncertainty = recover_occluded_corners(im, partial)
                missing_edges = (partial_uncertainty or {}).get('missing_edges', [])
                if not missing_edges:
                    missing_edges = [0, 1, 2, 3]
                sensitivity = occlusion_sensitivity(im, partial, missing_edges) if validate else {}
                if debug_callback is not None:
                    debug_callback(view_id, kind, 'paper', im, partial, None, None)
                try:
                    provisional_rect, _, _ = rectify(im, partial)
                    provisional_mask = refine_side_toe_mask(provisional_rect, foot_mask(provisional_rect))
                    provisional_mm, provisional_reason = side_length(provisional_mask)
                    if debug_callback is not None:
                        debug_callback(view_id, kind, 'rectified', im, partial, provisional_rect, None)
                        debug_callback(view_id, kind, 'mask', im, partial, provisional_rect, provisional_mask)
                    ends = side_endpoints(provisional_mask, return_info=True)
                    details = ends[1] if ends else None
                    details = {**(details or {}), 'a4_uncertainty': sensitivity, 'reconstruction': partial_uncertainty}
                except (cv2.error, ValueError):
                    provisional_mm, provisional_reason, provisional_mask, details = (None, 'homography_failed', None, None)
                overlay = draw_paper(im, partial, status='A4 INFERRED / ' + (partial_uncertainty or {}).get('status', 'PROVISIONAL').upper())
                bounds = sensitivity.get('length_range_mm')
                if bounds:
                    cv2.putText(overlay, f'SENSITIVITY {bounds[0]:.1f}~{bounds[1]:.1f}mm', (20, max(34, im.shape[0] - 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                q = order_quad(partial)
                for a, b in ((q[0], q[1]), (q[2], q[1])):
                    cv2.arrowedLine(overlay, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (255, 40, 190), 2, cv2.LINE_AA, tipLength=0.025)
                cv2.circle(overlay, tuple(np.rint(q[1]).astype(int)), 9, (15, 0, 240), 2, cv2.LINE_AA)
                return FrameAnalysis(view_id, kind, False, round(provisional_mm, 2) if provisional_mm is not None else None, 'partly_occluded_a4_estimated_not_verified', None, False, partial.round(1).tolist(), int(np.count_nonzero(provisional_mask)) if provisional_mask is not None else 0, overlay, 'unverified_a4_provisional', details)
        return FrameAnalysis(view_id, kind, False, None, str(exc), None, False, None, 0, im)
def analyze_batch(tops, sides, debug_callback=None, validate=False):
    items = []
    for i, im in enumerate(tops):
        items.append(analyze_frame(im, 'top', f'top-{i + 1}', debug_callback=debug_callback, validate=validate))
    for i, im in enumerate(sides):
        items.append(analyze_frame(im, 'side', f'side-{i + 1}', debug_callback=debug_callback, validate=validate))
    top_items = [o for o in items if o.kind == 'top']
    width_obs = [Observation(o.view_id, 'width', o.mm or 0.0,
                             o.corner_score is not None, o.mask_pixels > 0,
                             o.accepted, 0.0) for o in top_items]
    top_obs = [Observation(o.view_id, 'length', o.top_length_mm or 0.0,
                           o.corner_score is not None, o.mask_pixels > 0,
                           o.measurement_class == 'verified_plane', 0.0)
               for o in top_items]
    top_result = fuse(top_obs).as_dict()
    res = {'width': fuse(width_obs).as_dict(), 'top_length': top_result,
           'length': {**top_result, 'source': 'top_a4_heel_edge'}}
    return (items, res)
@dataclass(frozen=True)
class Observation:
    view_id: str
    kind: str; mm: float; paper_valid: bool; foot_valid: bool; view_valid: bool; geometric_error_px: float = 0.0
@dataclass
class FusionResult:
    accepted_mm: float | None; status: str
    used_views: list[str]; rejected: dict[str, str]; spread_mm: float | None; observations: dict[str, float]
    def as_dict(self):
        return asdict(self)
# L07 강건 추정 개념
def fuse(observations: Sequence[Observation], *, min_consensus=2) -> FusionResult:
    if min_consensus < 2:
        raise ValueError('at least two independently valid views required')
    rejects = {}; accepted = []
    for o in observations:
        if not np.isfinite(o.mm) or o.mm <= 0:
            rejects[o.view_id] = 'nonfinite_or_nonpositive_measurement'
        elif not o.paper_valid:
            rejects[o.view_id] = 'paper_not_validated'
        elif not o.foot_valid:
            rejects[o.view_id] = 'foot_not_validated'
        elif not o.view_valid:
            rejects[o.view_id] = 'view_not_validated'
        elif not np.isfinite(o.geometric_error_px) or o.geometric_error_px < 0:
            rejects[o.view_id] = 'invalid_geometry_error'
        else:
            accepted.append(o)
    if len(accepted) < min_consensus:
        return FusionResult(None, 'insufficient_valid_views', [], rejects, None, {o.view_id: o.mm for o in observations})
    kinds = {o.kind for o in accepted}
    if len(kinds) != 1:
        raise ValueError('do not mix length/width; fuse separately')
    values = np.asarray([o.mm for o in accepted], float); centre = float(np.median(values))
    mad = float(np.median(np.abs(values - centre))); threshold = max(3.0, 3.0 * 1.4826 * mad)
    candidates = [o for o in accepted if abs(o.mm - centre) <= threshold]
    for o in accepted:
        if o not in candidates:
            rejects[o.view_id] = 'inconsistent_with_other_views'
    if len(candidates) < min_consensus:
        return FusionResult(None, 'no_stable_consensus', [], rejects, None, {o.view_id: o.mm for o in observations})
    arr = np.array([o.mm for o in candidates])
    if len(candidates) == 2 and np.ptp(arr) > 12:
        return FusionResult(None, 'two_views_disagree', [], rejects, float(np.ptp(arr)), {o.view_id: o.mm for o in observations})
    errors = np.array([o.geometric_error_px for o in candidates], float)
    weights = np.clip(1.0 / (1.0 + errors / 2.0), 0.25, 1.0); weights /= weights.sum()
    estimate = float(np.sum(weights * arr)); spread = float(np.ptp(arr)) if len(arr) > 1 else 0.0
    return FusionResult(estimate, 'provisional' if len(candidates) < 3 else 'cross_view_consistent', [o.view_id for o in candidates], rejects, spread, {o.view_id: o.mm for o in observations})
# L09 CNN 분류 개념 + 사용자 YOLO 모델
def analyze_arch(sides, weights, indices=None):
    if not weights.is_file():
        return {'status': 'weights_missing', 'observations': []}
    try:
        from ultralytics import YOLO
    except ImportError:
        return {'status': 'ultralytics_not_installed', 'observations': []}
    try:
        model = YOLO(str(weights))
        if model.task != 'segment':
            return {'status': 'unsupported_task', 'observations': []}
        values = model.names.values() if isinstance(model.names, dict) else model.names
        if {str(v).lower() for v in values} != set(ARCH_KO):
            return {'status': 'wrong_classes', 'observations': []}
    except Exception as exc:
        return {'status': 'model_load_failed', 'detail': str(exc), 'observations': []}
    observations = []
    for index, image in enumerate(sides, 1):
        if indices is not None and index not in indices:
            continue
        name = f'side-{index}'
        try:
            result = model.predict(image, conf=0.25, imgsz=640, verbose=False)[0]
            if result.boxes is None or len(result.boxes) == 0 or result.masks is None:
                observations.append({'view_id': name, 'status': 'no_detection'})
                continue
            k = int(result.boxes.conf.argmax().item())
            if k >= len(result.masks.data):
                observations.append({'view_id': name, 'status': 'no_mask'})
                continue
            cls = str(result.names[int(result.boxes.cls[k].item())]).lower()
            mask = result.masks.data[k].cpu().numpy()
            mask = cv2.resize(mask, (image.shape[1], image.shape[0])) > 0.5
            if cls not in ARCH_KO or int(mask.sum()) < 20:
                observations.append({'view_id': name, 'status': 'invalid_mask'})
                continue
            overlay = image.copy()
            overlay[mask] = cv2.addWeighted(image, 0.55, np.full_like(image, (60, 170, 80)), 0.45, 0)[mask]
            box = result.boxes.xyxy[k].cpu().numpy().astype(int)
            cv2.rectangle(overlay, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (20, 140, 70), 2)
            conf = float(result.boxes.conf[k].item())
            cv2.putText(overlay, f'YOLO: {cls.upper()} {conf:.1%}', (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 100, 40), 2, cv2.LINE_AA)
            observations.append({'view_id': name, 'status': 'detected', 'label': cls, 'confidence': round(conf, 4), 'overlay': overlay})
        except Exception as exc:
            observations.append({'view_id': name, 'status': 'inference_failed', 'detail': str(exc)})
    votes = Counter((o['label'] for o in observations if o['status'] == 'detected'))
    valid_count = sum(votes.values()); label, count = votes.most_common(1)[0] if votes else (None, 0)
    consistent = valid_count >= 2 and count >= 2 and (count / valid_count >= 2 / 3)
    return {'status': 'consistent' if consistent else 'inconclusive', 'label': label if consistent else None, 'label_ko': ARCH_KO[label] if consistent else None, 'observations': observations}
def measure_overlay(rect, mask, kind):
    image = rect.copy(); h, w = mask.shape
    if kind == 'top':
        ends = top_endpoints(mask)
        if ends is not None:
            (xl, yl), (xr, yr) = ends
            # Both REAL forefoot contour endpoints are on the same row of the toes-up
            # mask: a row here, or a column when the paper was photographed landscape.
            # Draw the direct endpoint-to-endpoint segment. No perpendicular
            # projection onto the A4 baseline is used for the width overlay.
            assert yl == yr or xl == xr, 'Forefoot width endpoints must lie across the A4 short edge'
            cv2.line(image, (xl, yl), (xr, yr), (0, 0, 225), 3, cv2.LINE_AA)
            for x, y in ends:
                cv2.circle(image, (x, y), 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(image, (x, y), 5, (0, 0, 230), -1, cv2.LINE_AA)
            width_mm = (abs(xr - xl) + abs(yr - yl)) / 2
            if yl == yr:
                label_xy = (max(5, (xl+xr)//2-53), max(24, yl - 15))
            else:
                label_xy = (min(w - 115, xl + 12), max(24, (yl + yr)//2))
            cv2.putText(image, f'{width_mm:.2f} mm', label_xy,
                        cv2.FONT_HERSHEY_SIMPLEX, .49, (0, 0, 225), 2, cv2.LINE_AA)
        length, info = top_length(mask)
        if length is not None:
            heel = tuple(info['heel_xy']); toe = tuple(info['toe_xy'])
            # Draw the projected longitudinal distance, not a diagonal chord.
            start = (heel[0], toe[1]) if info['long_axis'] == 'x' else (toe[0], heel[1])
            cv2.line(image, heel, start, (255, 160, 0), 2, cv2.LINE_AA)
            cv2.line(image, start, toe, (255, 100, 0), 2, cv2.LINE_AA)
            for pt in (start, toe):
                cv2.circle(image, pt, 5, (255, 100, 0), -1)
            cv2.putText(image, f'L: {length:.2f} mm', (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 100, 0), 2, cv2.LINE_AA)
    else:
        endpoints = side_endpoints(mask)
        if endpoints is not None:
            (xl, yl), (xr, yr) = endpoints; baseline_y = h - 10
            cv2.line(image, (0, baseline_y), (w - 1, baseline_y), (115, 115, 115), 1, cv2.LINE_AA)
            for x, y in endpoints:
                cv2.line(image, (x, y), (x, baseline_y), (255, 160, 0), 2, cv2.LINE_AA)
                cv2.circle(image, (x, y), 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(image, (x, y), 5, (0, 0, 230), -1, cv2.LINE_AA)
                corner = 11; step = corner if x == xl else -corner
                cv2.line(image, (x, baseline_y - corner), (x + step, baseline_y - corner), (255, 160, 0), 1, cv2.LINE_AA)
                cv2.line(image, (x + step, baseline_y - corner), (x + step, baseline_y), (255, 160, 0), 1, cv2.LINE_AA)
            dim_y = baseline_y - 23
            cv2.arrowedLine(image, (xl, dim_y), (xr, dim_y), (0, 0, 225), 2, cv2.LINE_AA, tipLength=0.018)
            cv2.arrowedLine(image, (xr, dim_y), (xl, dim_y), (0, 0, 225), 2, cv2.LINE_AA, tipLength=0.018)
            length_mm = (xr - xl) / 2.0
            cv2.putText(image, f'{length_mm:.2f} mm', (max(5, (xl + xr) // 2 - 55), max(23, dim_y - 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 0, 225), 2, cv2.LINE_AA)
    return image
def panel(image, name, size=(360, 230)):
    w, h = size; tile = np.full((h + 33, w, 3), (247, 249, 247), np.uint8)
    cv2.putText(tile, name, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (36, 96, 60), 1, cv2.LINE_AA)
    if image is not None:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        ih, iw = image.shape[:2]; scale = min(w / iw, h / ih)
        resized = cv2.resize(image, (round(iw * scale), round(ih * scale))); x = (w - resized.shape[1]) // 2
        y = 33 + (h - resized.shape[0]) // 2; tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return tile
# L01 영상 합성 및 시각화
def stage_sheet(frame, stages, arch=None):
    source = stages.get('resized')
    if frame.kind == 'side':
        status = str(arch.get('label') or arch.get('status', 'none')) if arch else 'not selected / unavailable'
        overlay = arch.get('overlay') if arch else None
        # Keep the same sheet dimensions for all_stages.jpg concatenation.
        imgs = [panel(source, '01 ORIGINAL'), panel(overlay, '02 YOLO: ' + status),
                panel(None, '03 ARCH ONLY'), panel(None, 'A4 NOT REQUIRED'),
                panel(None, 'NO LENGTH / WIDTH MEASUREMENT'), panel(None, 'SIDE VIEW')]
        return cv2.vconcat([cv2.hconcat(imgs[:3]), cv2.hconcat(imgs[3:])])
    quad = stages.get('quad'); rect = stages.get('rectified'); mask = stages.get('mask')
    status = 'A4 LOWER-RIGHT ESTIMATED' if frame.measurement_class == 'extrapolated_bottom_edge_provisional' else 'A4 INFERRED / LENGTH ESTIMATE' if frame.measurement_class == 'unverified_a4_provisional' else 'TOP-OBLIQUE / PLANAR LENGTH' if frame.measurement_class == 'top_oblique_verified_paper' else None
    paper = draw_paper(source, quad, status) if source is not None else None
    if frame.kind == 'side' and quad is not None and (frame.reason == 'partly_occluded_a4_estimated_not_verified') and (paper is not None):
        q = order_quad(quad)
        for a, b in ((q[0], q[1]), (q[2], q[1])):
            cv2.arrowedLine(paper, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (255, 20, 180), 2, cv2.LINE_AA, tipLength=0.035)
        cv2.circle(paper, tuple(np.rint(q[1]).astype(int)), 9, (20, 30, 255), 3, cv2.LINE_AA)
        cv2.putText(paper, 'ESTIMATED INTERSECTION', (max(8, int(q[1, 0]) - 250), max(48, int(q[1, 1]) - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (30, 30, 20), 2, cv2.LINE_AA)
    uncertainty = (frame.endpoint_info or {}).get('corner_error_propagation', {})
    scenario = next((v for v in uncertainty.get('scenarios', []) if v['corner_perturbation_px'] == 5.0), None)
    result = measure_overlay(rect, mask, frame.kind) if rect is not None and mask is not None else None
    if result is not None and scenario and (scenario['length_or_width_min_mm'] is not None):
        text = f"A4 +/-5px: {scenario['length_or_width_min_mm']:.1f}~{scenario['length_or_width_max_mm']:.1f}mm"
        cv2.rectangle(result, (4, result.shape[0] - 30), (min(result.shape[1] - 4, 355), result.shape[0] - 3), (255, 255, 255), -1)
        cv2.putText(result, text, (8, result.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (35, 55, 215), 1, cv2.LINE_AA)
    result_text = f'{frame.mm:.2f} mm' if frame.mm is not None else 'NOT MEASURED'
    if frame.mm is None and result is not None:
        # Show the diagnostic without inventing an endpoint or a length.
        short_reason = 'CHECK FOOT / CROPPED END' if 'contour' in frame.reason or 'endpoint' in frame.reason else 'CHECK A4 / VIEW'
        cv2.putText(result, short_reason, (9, min(result.shape[0]-12, 40)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 2, cv2.LINE_AA)
    if frame.measurement_class in ('unverified_a4_provisional', 'extrapolated_bottom_edge_provisional') and frame.mm is not None:
        result_text += ' (EST.)'
    if frame.kind == 'side':
        prediction = arch.get('overlay') if arch else None
        extra_text = 'YOLO: ' + (str(arch.get('label') or arch.get('status', 'none')) if arch else 'not selected / unavailable'); extra = prediction
    else:
        extra_text = 'RESULT: ' + result_text; extra = np.full((225, 360, 3), (244, 249, 246), np.uint8)
        cv2.putText(extra, 'FOOT WIDTH', (36, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (36, 93, 61), 2, cv2.LINE_AA)
        cv2.putText(extra, result_text, (35, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (34, 74, 48), 2, cv2.LINE_AA)
        top_text = f'LENGTH: {frame.top_length_mm:.2f} mm' if frame.top_length_mm is not None else 'LENGTH: NOT MEASURED'
        cv2.putText(extra, top_text, (20, 185), cv2.FONT_HERSHEY_SIMPLEX, .65, (34, 74, 48), 2, cv2.LINE_AA)
    estimated = frame.measurement_class == 'unverified_a4_provisional'
    imgs = [panel(source, '01 ORIGINAL'), panel(paper, '02 A4 ESTIMATED' if estimated else '02 A4 CORNERS'), panel(rect, '03 HOMOGRAPHY'), panel(mask, '04 FOOT MASK'), panel(result, '05 MEASURE  ' + result_text), panel(extra, '06 ' + extra_text)]
    return cv2.vconcat([cv2.hconcat(imgs[:3]), cv2.hconcat(imgs[3:])])
def show_images(paths):
    if sys.platform.startswith('linux') and (not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY'))):
        print('화면이 없는 환경이므로 결과 이미지만 저장했습니다.')
        return
    if 'NONE' in cv2.getBuildInformation().split('GUI:', 1)[-1].splitlines()[0].upper():
        print('OpenCV GUI가 없어 이미지 파일만 저장했습니다.')
        return
    try:
        cv2.namedWindow('FootFrame', cv2.WINDOW_NORMAL); index = 0
        while True:
            image = read_image(paths[index]); h, w = image.shape[:2]; scale = min(1.0, 1250 / w, 850 / h)
            if scale < 1:
                image = cv2.resize(image, (round(w * scale), round(h * scale)))
            cv2.imshow('FootFrame', image); key = cv2.waitKeyEx(0)
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('n'), ord('N'), 83, 2555904, 65363):
                index = (index + 1) % len(paths)
            if key in (ord('p'), ord('P'), 81, 2424832, 65361):
                index = (index - 1) % len(paths)
        cv2.destroyAllWindows()
    except cv2.error as exc:
        print(f'결과 창을 열 수 없습니다: {exc}')
def main(argv=None):
    parser = argparse.ArgumentParser(description='FootFrame: 단일 Python 파일, 강의 기반 발 측정')
    parser.add_argument('--top', nargs='+', type=Path, default=find_photos(ROOT / 'samples/top'))
    parser.add_argument('--side', nargs='+', type=Path, default=find_photos(ROOT / 'samples/side'))
    parser.add_argument('--weights', type=Path, default=next((p for p in (ROOT / 'models/arch_best.pt', ROOT / 'arch_best.pt', ROOT / 'best.pt', ROOT / 'models/best.pt') if p.is_file()), ROOT / 'models/arch_best.pt'))
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--arch-side-indices', nargs='+', type=int, default=None, help='YOLO에 사용할 측면 사진 번호 (1부터 시작, 미지정 시 전체)')
    parser.add_argument('--no-arch', action='store_true', help='YOLO 제외')
    parser.add_argument('--no-display', action='store_true', help='창을 열지 않고 파일만 저장')
    parser.add_argument('--validate', action='store_true', help='느린 A4 모서리 오차 전파 및 가림 민감도 시험')
    parser.add_argument('--no-all-stages', action='store_true', help='전체 통합 사진 생성 생략(추가 경량화)')
    args = parser.parse_args(argv)
    if len(args.top) < 2 or len(args.side) < 2:
        parser.error('위쪽·측면 사진을 각각 최소 2장 입력해야 합니다.')
    if args.arch_side_indices is not None and (len(set(args.arch_side_indices)) != len(args.arch_side_indices) or any(i < 1 or i > len(args.side) for i in args.arch_side_indices)):
        parser.error('--arch-side-indices에는 중복 없는 유효한 측면 사진 번호를 입력하세요.')
    out = args.output
    out.mkdir(parents=True, exist_ok=True); tops = [resize_image(read_image(p)) for p in args.top]
    sides = [resize_image(read_image(p)) for p in args.side]; stage_cache = {}
    def capture(view_id, kind, stage, image, quad, rect, mask):
        item = stage_cache.setdefault(view_id, {})
        if stage == 'resized':
            item['resized'] = image.copy()
        if quad is not None:
            item['quad'] = quad.copy()
        if rect is not None:
            item['rectified'] = rect.copy()
        if mask is not None:
            item['mask'] = mask.copy()
    print('사진 분석 중...')
    frames, fusion = analyze_batch(tops, sides, debug_callback=capture, validate=args.validate)
    if args.validate:
        for frame, original in zip(frames, [*tops, *sides]):
            if frame.paper_corners is None or frame.mm is None:
                continue
            impact = corner_error_propagation(original, frame.paper_corners, frame.kind)
            frame.endpoint_info = {**(frame.endpoint_info or {}), 'corner_error_propagation': impact}
    arch = {'status': 'disabled', 'observations': []} if args.no_arch else analyze_arch(sides, args.weights, args.arch_side_indices)
    arch['selected_view_ids'] = [f'side-{i}' for i in (args.arch_side_indices if args.arch_side_indices is not None else range(1, len(sides)+1))] if not args.no_arch else []
    print(f"YOLO: {arch['status']}")
    predictions = {o['view_id']: o for o in arch.get('observations', [])}; paths = []
    # 위 사진 발 윤곽을 A4 평면(1 mm/px, 뒤꿈치 변 기준)으로 저장 -> run_all.py 가 3D 발 점군을 깎는 데 사용
    for frame in frames:
        cache = stage_cache.get(frame.view_id, {})
        if frame.kind != 'top' or cache.get('mask') is None or cache.get('quad') is None:
            continue
        outline = a4_outline_mask(cache['mask'], cache['quad'])
        if outline is not None:
            frame.a4_outline_mask = f'{frame.view_id}_a4_mask.png'
            save_image(out / frame.a4_outline_mask, outline)
    for frame in frames:
        result = stage_sheet(frame, stage_cache.get(frame.view_id, {}), predictions.get(frame.view_id))
        path = out / f'{frame.view_id}.jpg'; save_image(path, result); paths.append(path)
    if not args.no_all_stages:
        stages_path = out / 'all_stages.jpg'
        save_image(stages_path, cv2.vconcat([read_image(p) for p in paths]))
    length = fusion['length']['accepted_mm']
    width = fusion['width']['accepted_mm']; status = arch.get('label_ko') or arch['status']
    side_frames = [f for f in frames if f.kind == 'side']
    top_frames = [f for f in frames if f.kind == 'top']
    # The summary grows with the number of input photos instead of stopping at four.
    columns, column_width, row_height = 2, 505, 43
    all_rows = [('TOP / WIDTH + LENGTH', top_frames), ('SIDE / ARCH ONLY', side_frames)]
    summary_height = 315 + sum(36 + ((len(group) + columns - 1) // columns) * row_height for _, group in all_rows) + 25
    summary = np.full((max(420, summary_height), 1050, 3), (249, 251, 249), np.uint8)
    cv2.putText(summary, 'FootFrame | Measurement Results', (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (26, 89, 50), 2, cv2.LINE_AA)
    for y, label, val in [(127, 'LENGTH', length), (207, 'WIDTH', width)]:
        value = f'{val:.2f} mm' if val is not None else 'ON HOLD'
        cv2.putText(summary, f'{label}: {value}', (38, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (28, 63, 42), 2, cv2.LINE_AA)
    cv2.putText(summary, 'LENGTH SOURCE: ' + fusion['length']['source'], (38, 165), cv2.FONT_HERSHEY_SIMPLEX, .55, (28, 63, 42), 1, cv2.LINE_AA)
    cv2.putText(summary, 'YOLO ARCH: ' + str(arch.get('label') or arch['status']), (38, 277), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (26, 89, 50), 2, cv2.LINE_AA)
    y_start = 320
    for title, group in all_rows:
        cv2.putText(summary, f'{title}  ({len(group)} photos)', (35, y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 90, 48), 2, cv2.LINE_AA)
        y_start += 36
        for i, f in enumerate(group):
            y = y_start + (i // columns) * row_height
            x = 35 + (i % columns) * column_width
            if f.kind == 'side':
                pred = predictions.get(f.view_id, {})
                label = pred.get('label') or pred.get('status') or ('unavailable' if f.view_id in arch['selected_view_ids'] else 'not selected')
                cv2.putText(summary, f'{f.view_id}: YOLO {label}', (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (50, 85, 65), 1, cv2.LINE_AA)
                continue
            val = f'{f.mm:.2f}mm' if f.mm is not None else 'NO RESULT'
            if f.kind == 'top' and f.top_length_mm is not None:
                val += f' L:{f.top_length_mm:.2f}mm'
            suffix = 'ESTIMATE / NOT FUSED' if f.measurement_class in ('unverified_a4_provisional', 'extrapolated_bottom_edge_provisional') else 'TOP-OBLIQUE' if f.measurement_class == 'top_oblique_verified_paper' else 'VERIFIED'
            cv2.putText(summary, f'{f.view_id}: {val}  {suffix}', (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (50, 85, 65), 1, cv2.LINE_AA)
        y_start += ((len(group) + columns - 1) // columns) * row_height
    summary_path = out / 'summary.jpg'; save_image(summary_path, summary)
    clean_arch = {**arch, 'observations': [{k: v for k, v in item.items() if k != 'overlay'} for item in arch.get('observations', [])]}
    record = {'measurement_mm': {'length': length, 'width': width}, 'fusion': fusion, 'frames': [f.json() for f in frames], 'arch': clean_arch, 'note': '발 길이는 A4 평면 투영값입니다. A4 변을 연장해서 추정한 모서리가 포함된 사진은 측정값을 별도로 표시하고 융합에서 제외합니다.'}
    (out / 'results.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'발 길이: {length} mm / 발볼: {width} mm / 아치: {status}'); print(f'결과 저장: {out.resolve()}')
    if not args.no_display:
        print('결과 창: n 다음 / p 이전 / q 닫기'); show_images([summary_path, *paths])
    return record
if __name__ == '__main__':
    main()
