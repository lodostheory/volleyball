# -*- coding: utf-8 -*-
"""
코트 자동 인식 — 고정 카메라로 엔드라인 뒤에서 찍은 영상에서 배구 코트의 네 모서리를 찾는다.

① 영상 곳곳의 화면 25장의 중앙값 → 움직이는 선수가 지워진 빈 코트 배경 (카메라가 움직이면 여기서 알아채고 그만둔다)
② 배경에서 가는 선(둘레와 색이 다른 띠)을 찾아 이어 붙임 → 세로 방향 선(사이드라인 후보) · 가로 방향 선
③ 사이드라인 후보 두 개 + 가로선 하나가 실제 코트의 어느 선인지 가정하고, 카메라(화각 · 높이 · 위치 · 기울기)를 계산한다.
   체육관 바닥에는 9인제(10.5×21m)와 6인제(9×18m) 선이 같은 네트를 가운데 두고 겹쳐 있는 일이 많고 농구 · 배드민턴 선도 섞여 있으므로,
   코트 선 전부와 네트 흰 띠(높이 1.9~2.5m)가 화면의 선과 얼마나 맞는지로 점수를 매겨 고른다
④ 고른 후보를 화면의 선에 딱 맞게 다듬는다. 엔드라인이 화면 밖이거나 가려져 있어도 규격과 원근으로 모서리를 계산할 수 있다
"""
from __future__ import annotations

import cv2
import numpy as np

SIZES = {'9': (10.5, 21.0), '6': (9.0, 18.0)}
NET_H = np.arange(1.9, 2.52, 0.04)
HUE0, HUE1 = 0.78, 0.9       # 두 선의 색(둘레와 달라지는 방향)이 이만큼 비슷해야 같은 색으로 본다


class CourtError(Exception):
    """사용자에게 그대로 보여 줄 수 있는 실패 이유"""


# ---------------------------------------------------------------------------------------------
# ① 배경
# ---------------------------------------------------------------------------------------------
def background(path: str, n: int = 25) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    try:
        for f in np.linspace(total * 0.03, total * 0.97, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = cap.read()
            if ok:
                frames.append(img)
    finally:
        cap.release()
    if len(frames) < 5:
        raise CourtError('영상을 읽지 못했습니다')
    moved = camera_moves(frames)
    if moved > 0.3:
        raise CourtError('카메라가 움직이는 영상이라 코트를 자동으로 찾을 수 없습니다. 삼각대에 고정해 찍은 영상이 필요합니다')
    out = np.empty_like(frames[0])
    for y in range(0, out.shape[0], 120):                    # 나눠서 계산해 메모리를 아낀다
        out[y:y + 120] = np.median(np.stack([f[y:y + 120] for f in frames]), axis=0)
    return out


def camera_moves(frames) -> float:
    """가운데 화면과 견주어 배경이 밀린 화면의 비율 (0 = 고정 카메라)"""
    orb = cv2.ORB_create(1500)
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (960, 540)) for f in frames]
    k0, d0 = orb.detectAndCompute(small[len(small) // 2], None)
    if d0 is None:
        return 0.0
    bf, bad, n = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True), 0, 0
    for i, g in enumerate(small):
        if i == len(small) // 2:
            continue
        k, d = orb.detectAndCompute(g, None)
        n += 1
        if d is None:
            bad += 1
            continue
        m = sorted(bf.match(d0, d), key=lambda x: x.distance)[:300]
        if len(m) < 30:
            bad += 1
            continue
        mv = np.array([np.subtract(k[x.trainIdx].pt, k0[x.queryIdx].pt) for x in m])
        bad += np.mean(np.hypot(*mv.T) < 2.5) < 0.35         # 고정이면 대부분의 특징점이 제자리
    return bad / max(1, n)


# ---------------------------------------------------------------------------------------------
# ② 선 찾기
# ---------------------------------------------------------------------------------------------
def _lsd(img):
    seg = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(img)[0]
    return np.zeros((0, 4), np.float32) if seg is None else seg.reshape(-1, 4)


def _merge(seg, tol, min_len, top):
    """같은 직선 위의 토막들을 이어 붙인다 → [(실제로 덮은 길이, x1, y1, x2, y2)]"""
    if not len(seg):
        return np.zeros((0, 5))
    seg = seg[np.argsort(-np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]))]
    P, used, out = seg.reshape(-1, 2, 2).astype(np.float64), np.zeros(len(seg), bool), []
    for i in range(min(len(seg), 1500)):
        if used[i]:
            continue
        a, b = P[i]
        for _ in range(3):
            d = (b - a) / np.hypot(*(b - a))
            g = (np.abs((P - a) @ np.array([-d[1], d[0]])).max(1) < tol) & ~used
            if not g.any():
                break
            q, w = P[g].reshape(-1, 2), np.repeat(np.hypot(*(P[g][:, 1] - P[g][:, 0]).T), 2)
            c = (q * w[:, None]).sum(0) / w.sum()
            u = np.linalg.svd((q - c) * w[:, None] ** 0.5, full_matrices=False)[2][0]
            t = (q - c) @ u
            a, b = c + u * t.min(), c + u * t.max()
        used[i] = True
        if not g.any():
            continue
        used |= g
        t = np.sort((P[g] - a) @ ((b - a) / np.hypot(*(b - a))), 1)
        cov, end = 0.0, -1e9
        for s0, e0 in t[np.argsort(t[:, 0])]:
            cov += max(0, e0 - max(end, s0))
            end = max(end, e0)
        if cov >= min_len:
            out.append((cov, *a, *b))
    out.sort(reverse=True)
    return np.array(out[:top]).reshape(-1, 5)


def find_nets(img, top=6):
    """네트의 흰 윗띠 · 아랫띠 한 쌍 → [(점수, 윗띠 왼끝, 윗띠 오른끝, 아랫띠 왼끝, 아랫띠 오른끝)]
    두 띠는 나란하고, 양 끝이 맞고, 길이가 간격(약 1m)의 8~14배"""
    h, w = img.shape[:2]
    u = h / 1080
    l = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0], (5, 3), 0).astype(np.float32)
    raw = np.zeros((h, w), bool)
    for o in (5, 9):
        o = max(3, round(o * u))
        raw |= (l - np.maximum(np.roll(l, o, 0), np.roll(l, -o, 0))) > 4
    raw = raw.astype(np.uint8)
    raw[:8], raw[-8:] = 0, 0
    runs = []
    for sl in np.arange(-0.06, 0.0601, 0.006):
        M = np.float32([[1, 0, 0], [-sl, 1, sl * w / 2]])
        g = cv2.warpAffine(raw, M, (w, h), flags=cv2.INTER_NEAREST)
        g = cv2.dilate(g, np.ones((max(3, int(3 * u) | 1), 1), np.uint8))
        den = cv2.blur(g.astype(np.float32), (int(0.06 * w) | 1, 1))
        on = cv2.morphologyEx((den > 0.55).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, int(0.12 * w)), np.uint8))
        for y in np.flatnonzero(on.any(1)):
            e = np.flatnonzero(np.diff(np.concatenate([[0], on[y], [0]])))
            for a, b in zip(e[::2], e[1::2]):
                r = np.flatnonzero(g[y, a:b])
                a, b = a + r[0], a + r[-1]
                runs.append((float(g[y, a:b].mean()) * (b - a), sl, y + sl * (a - w / 2), y + sl * (b - w / 2), a, b))
    runs.sort(reverse=True)
    keep = []
    for r in runs:                                           # 같은 띠는 하나만
        if all(abs(r[2] + r[3] - k[2] - k[3]) > 10 * u or min(r[5], k[5]) - max(r[4], k[4]) < 0.5 * (r[5] - r[4]) for k in keep):
            keep.append(r)
            if len(keep) >= 90:
                break
    out = []
    for T in keep:
        for B in keep:
            x0, x1 = max(T[4], B[4]), min(T[5], B[5])
            W = max(T[5], B[5]) - min(T[4], B[4])
            if x1 - x0 < 0.6 * W or W < 0.15 * w:
                continue
            at = lambda r, x: r[2] + r[1] * (x - r[4])       # noqa: E731
            s0, s1 = at(B, x0) - at(T, x0), at(B, x1) - at(T, x1)
            s = (s0 + s1) / 2
            if s <= 0 or not 7.5 < W / s < 14.5 or max(s0, s1) > 1.35 * min(s0, s1) or at(T, w / 2) > 0.75 * h:
                continue
            q = (T[0] + B[0]) / (2 * W) - 2 * ((W - (T[5] - T[4])) + (W - (B[5] - B[4]))) / (2 * W) * 0.5
            a, b = min(T[4], B[4]), max(T[5], B[5])
            out.append((q, W, s, (a, at(T, a)), (b, at(T, b)), (a, at(B, a)), (b, at(B, b))))
    out.sort(reverse=True)
    pick = []
    for o in out:
        if all(max(abs(o[3][0] - p[3][0]), abs(o[4][0] - p[4][0]), abs(o[3][1] - p[3][1]), abs(o[5][1] - p[5][1])) > 0.02 * w for p in pick):
            pick.append(o)
    return [o for o in pick[:top] if o[0] > 0.45]


def match_nets(cams, nets, w, h):
    """가정마다 찾아 둔 네트와 맞는 정도 (안 맞으면 0): 네트 가운데 = 코트 가운데, 폭 8.5~12.5m, 윗띠 높이 1.95~2.6m, 아랫띠 0.85~1.65m"""
    best = np.zeros(len(cams), np.float32)
    P, front = project(cams, np.array([[-4.5, 0, 1.8], [4.5, 0, 1.8], [0, 0, 1.2], [0, 0, 2.4]]), w, h)
    ppm = np.hypot(*np.moveaxis(P[:, 1] - P[:, 0], -1, 0)) / 9
    up = (P[:, 2, 1] - P[:, 3, 1]) / 1.2                     # 네트 자리에서 높이 1m 가 몇 픽셀인지
    ppm, up = np.maximum(ppm, 1e-3), np.maximum(up, 1e-3)
    for q, W, _, tl, tr, bl, br in nets:
        mid = (tl[0] + tr[0]) / 2
        zt = 2.4 - ((tl[1] + tr[1]) / 2 - P[:, 3, 1]) / up
        zb = 2.4 - ((bl[1] + br[1]) / 2 - P[:, 3, 1]) / up
        off = np.abs((P[:, 2, 0] + P[:, 3, 0]) / 2 - mid) / ppm
        ok = front.all(1) & (off < 1.0) & (W / ppm > 8.5) & (W / ppm < 12.5) & (zt > 1.95) & (zt < 2.6) & (zb > 0.85) & (zb < 1.65)
        best = np.maximum(best, ok * q * (1 - 0.4 * off))
    return best


class Lines:
    """배경 그림에서 뽑은 선들과, 어떤 직선이 정말 '한 색으로 이어진 띠'인지 재는 도구"""

    def __init__(self, img):
        self.h, self.w = img.shape[:2]
        self.nets = find_nets(img)
        lab8 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        self.lab = cv2.GaussianBlur(lab8, (3, 3), 0).astype(np.float32) * np.float32([1, 1.6, 1.6])
        k, steep, flat = max(21, int(self.h / 26) | 1), [], []
        for ch in range(3):
            d = lab8[..., ch].astype(np.float32) - cv2.medianBlur(lab8[..., ch], k)
            for s in (1, -1):
                seg = _lsd(np.clip(s * d * (6 if ch == 0 else 14), 0, 255).astype(np.uint8))
                dx, dy = np.abs(seg[:, 2] - seg[:, 0]), np.abs(seg[:, 3] - seg[:, 1])
                ok = (np.hypot(dx, dy) > 0.023 * self.h) & (seg[:, 1] + seg[:, 3] > 0.7 * self.h)
                steep.append(seg[ok & (dy > 0.2 * dx)])
                flat.append(seg[ok & (dy < 0.15 * dx)])
        u = self.h / 1080
        self.steep = self._pick(_merge(np.concatenate(steep), 6 * u, 0.1 * self.h, 80), 26)
        l = self.lab[..., 0]                                 # 네트 흰 띠: 위아래보다 밝은 가로 띠 (어림 채점용)
        o = max(4, round(6 * u))
        up, dn = np.roll(l, o, 0), np.roll(l, -o, 0)
        self.tape = cv2.GaussianBlur(((l - np.maximum(up, dn)) > 6).astype(np.float32), (0, 0), 1.5 * u)
        self.tape = np.minimum(1, self.tape / 0.4)
        self.flat = self._pick(_merge(np.concatenate(flat), 4 * u, 0.15 * self.w, 80), 16)

    def _pick(self, L, top):
        if not len(L):
            return np.zeros((0, 8))
        r = [max((self.support(a[1:3], a[3:5], o, 3) for o in (5, 10)), key=lambda r: r[0]) for a in L]
        s = L[:, 0] * [q[0] for q in r]
        return np.column_stack([s, L[:, 1:], [q[4] for q in r]])[np.argsort(-s)][:top]      # 점수, x1, y1, x2, y2, 색 셋

    def sample(self, p):
        x = np.clip(np.rint(p[..., 0]).astype(int), 0, self.w - 1)
        y = np.clip(np.rint(p[..., 1]).astype(int), 0, self.h - 1)
        return self.lab[y, x]

    def support(self, a, b, off=6.0, reach=0, bright=False):
        """직선 a→b 를 따라 양옆과 다른 한 가지 색이 이어지는 비율 (0~1) → (비율, 점들, 점마다 어긋난 거리, 맞은 점, 색)"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(np.clip(np.hypot(*(b - a)) / 6, 8, 160))
        d = (b - a) / max(1e-6, np.hypot(*(b - a)))
        nrm, p = np.array([-d[1], d[0]]), a + (b - a) * np.linspace(0.01, 0.99, n)[:, None]
        sh = np.arange(-reach - 1, reach + 2)
        off = np.broadcast_to(np.asarray(off, float), (n,)) if np.ndim(off) == 0 else np.interp(np.linspace(0, 1, n), [0, 1], off)
        at = lambda e: self.sample(p[:, None] + (sh[None, :, None] + np.asarray(e)) * nrm)          # noqa: E731
        c, s1, s2 = at(0.0), at(off[:, None, None]), at(-off[:, None, None])
        v1, v2 = c - s1, c - s2
        v = np.where(v1 * v2 > 0, np.where(np.abs(v1) < np.abs(v2), v1, v2), 0)                       # 양쪽 모두와 같은 방향으로 달라야 선
        m = np.linalg.norm(v, axis=2)
        i = m.argmax(1)
        best, k = v[np.arange(n), i], m.max(1)
        if (k > 5).sum() < 3:
            return 0.0, p, np.zeros(n), np.zeros(n, bool), np.zeros(3)
        u = np.median(best[k > 5] / k[k > 5, None], axis=0)
        u /= max(1e-6, np.linalg.norm(u))
        if bright and u[0] < 0.5:
            return 0.0, p, np.zeros(n), np.zeros(n, bool), np.zeros(3)
        q = v @ u
        i = q.argmax(1)
        ok = (q.max(1) > 6) & (q.max(1) > 0.8 * m[np.arange(n), i])
        w = np.clip(q - 4, 0, None)
        dist = (w * sh).sum(1) / np.maximum(1e-6, w.sum(1))
        hue = u * np.array([0.4, 1.5, 1.5])                     # 색을 견줄 때는 밝기보다 색조를 크게 본다 (검은 선과 빨간 선 구분)
        return float(ok.mean()), p, dist, ok, hue / max(1e-6, np.linalg.norm(hue))


# ---------------------------------------------------------------------------------------------
# ③ 카메라: 코트 좌표 (x: 가운데 0, 오른쪽 +, y: 네트 0, 카메라 쪽 +, z: 위 +) → 화면
#    [화각 f, 요, 피치, 롤, 카메라 x, 네트까지 거리 D, 카메라 높이 H]
# ---------------------------------------------------------------------------------------------
def axes(yaw, pitch, roll):
    """코트의 (오른쪽, 먼 쪽, 아래)가 카메라 좌표(x 오른쪽, y 아래, z 앞)에서 어디를 향하는지"""
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    one = np.ones_like(cy)
    ex = np.stack([cy, sy * sp, sy * cp], -1)                # 요 → 피치
    ey = np.stack([-sy, cy * sp, cy * cp], -1)
    ez = np.stack([0 * one, cp, -sp], -1)
    r = lambda v: np.stack([cr * v[..., 0] - sr * v[..., 1], sr * v[..., 0] + cr * v[..., 1], v[..., 2]], -1)  # noqa: E731
    return r(ex), r(ey), r(ez)


def project(cam, pts, w, h):
    """cam (..., 7) · pts (m, 3) → (..., m, 2), 카메라 앞인지 (..., m)"""
    cam = np.asarray(cam)
    if cam.dtype != np.float32:
        cam = cam.astype(float)
    pts = np.asarray(pts, cam.dtype)
    ex, far, down = axes(cam[..., 1], cam[..., 2], cam[..., 3])
    x = pts[:, 0] - cam[..., 4, None]
    y = cam[..., 5, None] - pts[:, 1]                        # 카메라에서 앞으로 간 거리
    z = cam[..., 6, None] - pts[:, 2]                        # 카메라에서 아래로 간 거리
    P = x[..., None] * ex[..., None, :] + y[..., None] * far[..., None, :] + z[..., None] * down[..., None, :]
    front = P[..., 2] > 0.3
    d = np.where(front, P[..., 2], 1.0)[..., None]
    return P[..., :2] / d * cam[..., 0, None, None] + np.array([w / 2, h / 2], cam.dtype), front


def model_lines(size: str):
    """[(이름, 시작, 끝, 비중)] 분석할 규격과, 겹쳐 그려져 있을 수 있는 다른 규격"""
    out = []
    for s in ('9', '6'):
        W, L = SIZES[s][0] / 2, SIZES[s][1] / 2
        k = 1.0 if s == size else 0.9                        # 두 규격은 모양이 같아(1:2) 한쪽 선만 있으면 고른 규격으로 본다
        out += [(s + 'L', (-W, -L, 0), (-W, L, 0), k), (s + 'R', (W, -L, 0), (W, L, 0), k),
                (s + 'N', (-W, L, 0), (W, L, 0), k), (s + 'F', (-W, -L, 0), (W, -L, 0), 0.5 * k),
                (s + 'an', (-W, 3, 0), (W, 3, 0), 0.4 * k), (s + 'af', (-W, -3, 0), (W, -3, 0), 0.25 * k)]
    W = SIZES[size][0] / 2
    return out + [('C', (-W, 0, 0), (W, 0, 0), 0.4)]


def _clip(a, b, w, h):
    """화면 안에 보이는 부분만"""
    t0, t1, d = 0.0, 1.0, b - a
    for p, q in ((-d[0], a[0]), (d[0], w - 1 - a[0]), (-d[1], a[1]), (d[1], h - 1 - a[1])):
        if abs(p) < 1e-9:
            if q < 0:
                return None
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return (a + d * t0, a + d * t1) if t1 > t0 else None


def _visible(cam, a, b, w, h):
    """코트 위 선분을 화면에 옮긴 것 중 보이는 부분 → (시작, 끝, 선 굵기를 감안한 옆 간격 둘)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, 41)[:, None]
    p, front = project(cam, a + (b - a) * t, w, h)
    if front.sum() < 2:
        return None
    i = np.flatnonzero(front)
    c = _clip(p[i[0]], p[i[-1]], w, h)
    if c is None or np.hypot(*(c[1] - c[0])) < 0.05 * h:
        return None
    # 그 자리에서 5cm(선 굵기)가 몇 픽셀인지 → 선 밖을 견줄 간격
    _, far, down = axes(*cam[1:4])
    off = []
    for q in c:
        r = np.array([(q[0] - w / 2) / cam[0], (q[1] - h / 2) / cam[0], 1.0])
        k = r @ down
        z = cam[6] / k if k > 1e-3 else 40
        ppm = cam[0] / max(1.0, z)
        flat = abs(c[1][1] - c[0][1]) < 0.3 * abs(c[1][0] - c[0][0])
        off.append(np.clip(0.07 * ppm * (max(0.12, k) if flat else 1), 3.5, 22))
    return c[0], c[1], off


def _net(cam, L: Lines, nh):
    """높이 nh 인 네트의 흰 윗띠와 그 아래(약 1m) 아랫띠가 보이는 정도 (0~1.6)"""
    def tape(x0, x1, z):
        v = _visible(cam, (x0, 0, z), (x1, 0, z), L.w, L.h)
        return L.support(v[0], v[1], 6 * L.h / 1080, 4, bright=True)[0] if v is not None else 0.0
    t = tape(-4.6, 4.6, nh)
    if t < 0.2:
        return 0.0
    z = max((0.9, 0.97, 1.04), key=lambda d: tape(-4.6, 4.6, nh - d))
    t += 0.6 * tape(-4.6, 4.6, nh - z)
    for e in (-1, 1):                                        # 네트는 9.5~11m: 그 바깥까지 이어지는 띠는 벽 · 난간 · 바닥 선이거나 크기가 틀린 것
        t -= 0.6 * tape(e * 6.1, e * 7.6, nh) + 0.6 * tape(e * 6.1, e * 7.6, nh - z)
    return t - 2 * max(0.0, 2.12 - nh)                       # 2.1m 보다 낮은 네트는 드물다


def score(cam, L: Lines, size: str, reach=3, detail=False, net=1):
    """코트 선 · 네트 띠가 화면의 선과 맞는 정도"""
    w, h, tot, info, pts = L.w, L.h, 0.0, {}, []
    grp, got = {'9': 0.0, '6': 0.0, 'C': 0.0}, {}
    for name, a, b, k in model_lines(size):
        v = _visible(cam, a, b, w, h)
        if v is not None:
            got[name] = (k, a, b, v, *L.support(v[0], v[1], v[2], reach))
    hue = {}                                                 # 한 코트의 선은 모두 같은 색: 더 또렷한 사이드라인의 색을 기준으로
    for c in '96':
        q = [got[c + e] for e in 'LR' if c + e in got]
        hue[c] = max(q, key=lambda g: g[4])[8] if q else None
    for name, (k, a, b, v, s, p, dist, ok, u) in got.items():
        same = 1.0 if name == 'C' or hue[name[0]] is None else float(np.clip((u @ hue[name[0]] - HUE0) / (HUE1 - HUE0), 0, 1))
        info[name] = round(s * same, 2)
        if detail:
            info[name + '_u'] = None if name == 'C' else round(float(u @ hue[name[0]]), 2)
        grp[name[0]] += k * (s * same - 0.3)
        if s * same > 0.45:
            pts.append((np.asarray(a, float), np.asarray(b, float), p, dist, ok, v))
    tot = max(0.0, grp['9']) + max(0.0, grp['6']) + grp['C']
    if not net:
        return (tot, info, pts) if detail else tot
    best = max((_net(cam, L, nh), nh) for nh in NET_H[::net])
    found = float(match_nets(cam[None], L.nets, w, h)[0]) if L.nets else 0.0
    info['found'], tot = round(found, 2), tot + found
    tot += 2 * best[0] - 1.5 * max(0.0, 0.7 - best[0])        # 네트가 안 보이면 배구 코트가 아닐 가능성이 크다
    info['net'], info['netH'] = round(best[0], 2), round(float(best[1]), 2)
    tot -= 2.5 * (max(0.0, np.log(cam[0] / (1.0 * w))) + max(0.0, np.log(0.4 * w / cam[0])))   # 흔한 화각(가로 약 53~103도)에서 벗어나면 감점
    return (tot, info, pts) if detail else tot


def _cameras(v, s1, s2, g, f, c, widths, ys):
    """소실점 v 로 모이는 사이드라인 s1 · s2 (간격 widths)와, 네트에서 ys 만큼 떨어진 가로선 g → 화각 f 마다의 카메라"""
    ray = lambda q: np.column_stack([np.broadcast_to(np.asarray(q) - c, (len(f), 2)), f])          # noqa: E731
    far = ray(v)
    far /= np.linalg.norm(far, axis=1)[:, None]
    a, b = ray(g[:2]), ray(g[2:4])
    ex = np.cross(far, np.cross(a, b))
    nn = np.linalg.norm(ex, axis=1)
    if (nn < 1e-6).any():
        return []
    ex = ex / nn[:, None] * np.sign(ex[:, :1])
    down = np.cross(far, ex)
    if (down[:, 1] < 0.3).any():
        return []
    r = [ray(s[:2] if s[1] > s[3] else s[2:4]) for s in (s1, s2)]
    X = np.sort([(q * ex).sum(1) / (q * down).sum(1) for q in r], 0)
    m = (a + b) / 2
    k = (m * down).sum(1)
    if (k <= 1e-6).any():
        return []
    depth, ang, out = (m * far).sum(1) / k, _angles(ex, far, down), []
    for W in widths:
        H = W / np.maximum(1e-6, X[1] - X[0])
        for y in ys:
            D = depth * H + y
            ok = (H > 0.7) & (H < 12) & (D > 7) & (D < 45)
            if ok.any():
                out.append(np.column_stack([f, *ang, -(X[0] + X[1]) / 2 * H, D, H])[ok])
    return out


def rezoom(cam, L: Lines, size: str):
    """사이드라인과 네트 자리는 그대로 두고 화각만 촘촘히 바꿔 앞뒤 거리를 다시 맞춘다"""
    p, front = project(cam, np.array([[-4.5, 0, 0], [4.5, 0, 0], [-4.5, -5, 0], [4.5, -5, 0]], float), L.w, L.h)
    if not front.all():
        return []
    n = [np.cross([*p[i], 1.0], [*p[i + 2], 1.0]) for i in (0, 1)]
    v = np.cross(*n)
    if abs(v[2]) < 1e-9:
        return []
    c = np.array([L.w / 2, L.h / 2])
    f = L.w * np.geomspace(0.38, 1.6, 48)
    cams = _cameras(v[:2] / v[2], [*p[2], *p[0]], [*p[3], *p[1]], [*p[0], *p[1]], f, c, (9.0,), (0,))
    if not cams:
        return []
    cams = np.concatenate(cams)
    r = np.array([score(q, L, size, 4, net=0) for q in cams])
    out = []
    for i in np.argsort(-r):
        if all(abs(np.log(cams[i][0] / q[0])) > 0.08 for q in out):
            out.append(cams[i])
            if len(out) >= 3:
                break
    return out


def hypotheses(L: Lines, size: str):
    """사이드라인 후보 둘 + 가로선 하나로 만들 수 있는 카메라들 (N, 7)"""
    w, h, out = L.w, L.h, []
    S, F = L.steep, L.flat
    if len(S) < 2 or not len(F):
        return np.zeros((0, 7))
    c = np.array([w / 2, h / 2])
    f = w * np.geomspace(0.5, 1.5, 10)
    ln = np.cross(np.column_stack([S[:, 1:3], np.ones(len(S))]), np.column_stack([S[:, 3:5], np.ones(len(S))]))
    ys = [y for y in (0, 3, -3, 9, -9, 10.5, -10.5)]
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            if S[i][5:] @ S[j][5:] < HUE0:                   # 한 코트의 두 사이드라인은 같은 색
                continue
            v = np.cross(ln[i], ln[j])
            if abs(v[2]) < 1e-9:
                continue
            v = v[:2] / v[2]
            low = max(S[i][[2, 4]].min(), S[j][[2, 4]].min())
            if v[1] > low or abs(v[0] - w / 2) > w or v[1] < -h:   # 위쪽 한 점으로 모여야 한다
                continue
            for g in F:
                out += _cameras(v, S[i][1:5], S[j][1:5], g[1:5], f, c, (10.5, 9.0), ys)
    out = np.concatenate(out) if out else np.zeros((0, 7))
    return out[(np.abs(out[:, 3]) < 0.12) & (np.abs(out[:, 4]) < 10) & (np.abs(out[:, 1]) < 0.6)]


def _angles(ex, far, down):
    pitch = np.arcsin(np.clip(-down[:, 2], -1, 1))
    roll = np.arctan2(-down[:, 0], down[:, 1])
    yaw = np.arctan2(ex[:, 2], far[:, 2])
    return yaw, pitch, roll


# ---------------------------------------------------------------------------------------------
# ④ 고르기 · 다듬기
# ---------------------------------------------------------------------------------------------
def _coarse(cams, L: Lines, size: str):
    """많은 가정을 한꺼번에 어림 채점: 뽑아 둔 선 그림과 겹치는 정도"""
    q, maps = 4, []
    for S in (L.steep, L.flat):
        m = np.zeros((L.h // q + 1, L.w // q + 1), np.float32)
        for s in S:
            cv2.line(m, tuple(int(round(v / q)) for v in s[1:3]), tuple(int(round(v / q)) for v in s[3:5]), 1.0, 1)
        m = cv2.GaussianBlur(m, (0, 0), 1.6)
        maps.append(np.minimum(1, m / 0.25))
    tot = {'9': 0.0, '6': 0.0, 'C': 0.0}
    t = np.linspace(0.02, 0.98, 20)[:, None]
    for name, a, b, k in model_lines(size):
        a, b = np.asarray(a, float), np.asarray(b, float)
        p, front = project(cams, a + (b - a) * t, L.w, L.h)
        vis = front & (p[..., 0] >= 0) & (p[..., 0] < L.w) & (p[..., 1] >= 0) & (p[..., 1] < L.h)
        x, y = np.where(vis, p[..., 0], 0).astype(int) // q, np.where(vis, p[..., 1], 0).astype(int) // q
        v = maps[0 if name[1:] in ('L', 'R') else 1][y, x] * vis
        n = vis.sum(1)
        tot[name[0]] = tot[name[0]] + np.where(n >= 4, k * (v.sum(1) / np.maximum(n, 1) - 0.3), 0)
    s = np.maximum(0, tot['9']) + np.maximum(0, tot['6']) + tot['C']
    top = np.argsort(-s)[:40000]                             # 괜찮은 것만 네트 띠까지 본다
    t, net = np.linspace(-4.5, 4.5, 20), np.zeros(len(top))
    for nh in NET_H[::2]:
        v = 0
        for z, k in ((nh, 1.0), (nh - 0.95, 0.6)):
            p, front = project(cams[top], np.column_stack([t, 0 * t, 0 * t + z]), L.w, L.h)
            ok = front & (p[..., 0] >= 0) & (p[..., 0] < L.w) & (p[..., 1] >= 0) & (p[..., 1] < L.h)
            v = v + k * (L.tape[np.where(ok, p[..., 1], 0).astype(int), np.where(ok, p[..., 0], 0).astype(int)] * ok).mean(1)
        for x in (-6.8, 6.8):                                # 네트 바깥에서는 띠가 끝나야 한다
            for z in (nh, nh - 0.95):
                p, front = project(cams[top], np.column_stack([x + t[:6] / 9, 0 * t[:6], 0 * t[:6] + z]), L.w, L.h)
                ok = front & (p[..., 0] >= 0) & (p[..., 0] < L.w) & (p[..., 1] >= 0) & (p[..., 1] < L.h)
                v = v - 0.4 * (L.tape[np.where(ok, p[..., 1], 0).astype(int), np.where(ok, p[..., 0], 0).astype(int)] * ok).mean(1)
        net = np.maximum(net, v)
    out = np.full(len(s), -9.0)
    out[top] = s[top] + 2 * net
    return out


def refine(cam, L: Lines, size: str, rounds=6):
    """화면에서 실제로 찾은 선 위치에 카메라 값을 맞춘다 (가우스-뉴턴)"""
    cam = np.array(cam, float)
    step = np.array([cam[0] * 1e-4, 1e-5, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3])
    prior = np.array([0.15 * cam[0], 0.3, 0.3, 0.05, 3, 6, 1.5])
    start = cam.copy()
    for r in range(rounds):
        _, _, pts = score(cam, L, size, reach=9 if r < 2 else 5, detail=True, net=0)
        J, E = [], []

        def resid(c, a, b, q):                               # 옮겨 그린 직선에서 찾은 점까지의 거리
            p, fr = project(c, np.stack([a, b, (a + b) / 2, a * 0.75 + b * 0.25, a * 0.25 + b * 0.75]), L.w, L.h)
            p = p[fr]
            i, j = max(((i, j) for i in range(len(p)) for j in range(i)), key=lambda t: np.hypot(*(p[t[0]] - p[t[1]])))
            d = (p[i] - p[j]) / np.hypot(*(p[i] - p[j]))
            if d @ pts_dir < 0:
                d = -d
            return (q - p[j]) @ np.array([-d[1], d[0]])

        for a, b, p, dist, ok, v in pts:
            d = (v[1] - v[0]) / np.hypot(*(v[1] - v[0]))
            pts_dir = d
            q = (p + dist[:, None] * np.array([-d[1], d[0]]))[ok]
            if len(q) < 4:
                continue
            e = resid(cam, a, b, q)
            Jk = np.stack([(resid(cam + np.eye(7)[k] * step[k], a, b, q) - e) / step[k] for k in range(7)], 1)
            wt = 1 / np.maximum(1, np.abs(e) / 2) / np.sqrt(len(q))
            J.append(Jk * wt[:, None])
            E.append(e * wt)
        if len(J) < 3:
            return cam
        J, E = np.concatenate(J + [np.diag(0.3 / prior)]), np.concatenate(E + [(cam - start) * 0.3 / prior])
        cam = cam - np.linalg.lstsq(J, E, rcond=None)[0]
        if not (0.3 * L.w < cam[0] < 3 * L.w and 0.5 < cam[6] < 15 and 4 < cam[5] < 60):
            return start
    return cam


def corners_of(cam, L: Lines, size: str):
    W, Ln = SIZES[size][0] / 2, SIZES[size][1] / 2
    p, front = project(cam, np.array([[-W, -Ln, 0], [W, -Ln, 0], [W, Ln, 0], [-W, Ln, 0]], float), L.w, L.h)
    if not front.all() or np.abs(p).max() > 12 * L.w:
        return None                                          # 가까운 엔드라인이 카메라 뒤쪽
    return p


def detect(img, size: str = '9', top: int = 4, log=None) -> list[dict]:
    """배경 그림 → 코트 후보 [{corners, score, lines, cam}] (좋은 것부터)"""
    if size not in SIZES:
        raise ValueError('court size must be "9" or "6"')
    L = Lines(img)
    cams = hypotheses(L, size)
    if log:
        log(f'선 {len(L.steep)}+{len(L.flat)}개, 가정 {len(cams)}개')
    if not len(cams):
        return []
    near = match_nets(cams.astype(np.float32), L.nets, L.w, L.h) if L.nets else np.zeros(len(cams))
    if (near > 0).any():                                     # 네트를 찾았으면 네트와 맞는 가정만
        cams = cams[near > 0]
    if log:
        log(f'네트 {len(L.nets)}개, 네트와 맞는 가정 {int((near > 0).sum())}개')
    s = _coarse(cams.astype(np.float32), L, size)
    keep = []
    for i in np.argsort(-s)[:6000]:                          # 비슷한 것은 하나만
        c = cams[i]
        key = np.array([np.log(c[0]) / 0.15, c[1] / 0.03, c[2] / 0.03, c[4] / 0.4, c[5] / 1.0, c[6] / 0.25])
        if all(np.abs(key - k).max() > 1 for k, _ in keep):
            keep.append((key, c))
            if len(keep) >= 160:
                break
    full = sorted(((score(c, L, size, 6, net=0), i) for i, (_, c) in enumerate(keep)), reverse=True)[:70]
    full = sorted(((score(keep[i][1], L, size, 6, net=2), i) for _, i in full), reverse=True)[:12]
    out = []

    def add(cam):
        c = refine(cam, L, size)
        t, info, _ = score(c, L, size, 3, detail=True)
        q = corners_of(c, L, size)
        if q is not None:
            out.append({'corners': q, 'score': float(t), 'lines': info, 'cam': c})

    for _, i in full:
        add(keep[i][1])
    out.sort(key=lambda o: -o['score'])
    done = []
    for o in out[:]:                                         # 사이드라인이 서로 다른 상위 후보만 앞뒤 거리를 다시 맞춘다
        k = np.array([o['cam'][4], np.log(o['cam'][6]) * 5, o['cam'][1] * 20])
        if len(done) < 4 and all(np.abs(k - q).max() > 0.5 for q in done):
            done.append(k)
            for c in rezoom(o['cam'], L, size):
                add(c)
    out.sort(key=lambda o: -o['score'])
    pick = []
    for o in out:
        if all(np.abs(o['corners'][:2] - p['corners'][:2]).max() > 0.012 * L.w or np.abs(o['corners'] - p['corners']).max() > 0.06 * L.w for p in pick):
            pick.append(o)
    return pick[:top]


def detect_video(path, size: str = '9', bg=None, log=None) -> tuple[list[dict], np.ndarray]:
    """영상 파일 → (코트 후보들, 배경 그림). 후보: corners(원래 화면 픽셀) · score · sure(믿을 만한지)"""
    if bg is None:
        bg = background(path)
    k = max(1.0, bg.shape[1] / 1920)                         # 4K 영상은 줄여서 찾고 좌표를 되돌린다
    img = bg if k == 1 else cv2.resize(bg, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    found = detect(img, size, log=log)
    if not found:
        raise CourtError('바닥에서 코트 선을 찾지 못했습니다. 엔드라인 뒤에서 양쪽 사이드라인과 네트가 모두 보이게 고정해 찍은 영상이 필요합니다')
    out = [{'corners': [[round(float(x) * k, 1), round(float(y) * k, 1)] for x, y in o['corners']], 'score': round(o['score'], 2), 'sure': False} for o in found]
    out[0]['sure'] = out[0]['score'] >= 4.7 and (len(out) < 2 or out[0]['score'] - out[1]['score'] >= 0.35)
    return out, bg
