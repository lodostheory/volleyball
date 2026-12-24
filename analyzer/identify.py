"""선수 식별 — 사용자가 화면에서 번호를 매긴 선수(기준 모습)와 옷차림·코트 자리를 비교해
영상 속 사람이 명단의 누구인지 추정한다.

추적 번호(track)는 선수가 겹칠 때마다 새로 생기거나 서로 바뀌므로 그대로 믿지 않는다. 대신
  ① 옷차림: 관절 위치로 윗옷·팔·허벅지·정강이를 따로 떼어 낸 색 분포 (Lab 히스토그램)
  ② 자리: 9인제는 로테이션이 없어 선수마다 맡은 자리가 거의 일정하다 (6인제는 약하게만 반영)
  ③ 배타성: 같은 순간 한 선수는 한 명뿐 — 그 코트에 보이는 모두를 명단에 한꺼번에 짝지음
을 합쳐, 터치 전후 몇 초의 관측을 모아 정한다. 둘째 후보와 차이가 작으면 확신(conf)이 낮게 나온다.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

KP_THR = 0.4
LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
PART_W = {'torso': 0.45, 'arm': 0.2, 'thigh': 0.2, 'shin': 0.15}
APP_K = 14.0                      # 옷차림 닮은 정도(0~1)를 로그 점수로 바꾸는 배율
SIGMA = {'9': 3.0, '6': 6.0}      # 자리 어긋남 허용 (m)
NO_ONE = -9.0                     # 명단에 없는 사람(교체 선수·심판)으로 볼 때의 점수
WINDOW = 2.5                      # 터치 전후 몇 초의 관측을 모을지


def _strip(img, a, b, width):
    """a→b 선분을 따라가는 띠 모양 조각 (팔·다리)"""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    d = b - a
    n = float(np.hypot(*d))
    if n < 4:
        return None
    u = d / n
    v = np.array([-u[1], u[0]], np.float32) * max(1.5, width / 2)
    return _warp(img, [a + v, b + v, b - v, a - v], int(min(24, max(4, n))), 6)


def _warp(img, quad, w, h):
    M = cv2.getPerspectiveTransform(np.array(quad, np.float32), np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    return cv2.warpPerspective(img, M, (w, h))


def _hist(patches):
    ps = [p.reshape(-1, 3) for p in patches if p is not None and p.size]
    if not ps:
        return None
    px = cv2.cvtColor(np.concatenate(ps)[None], cv2.COLOR_BGR2LAB)
    L = cv2.calcHist([px], [0], None, [12], [0, 256]).ravel()
    L = np.convolve(np.pad(L, 1, mode='edge'), [0.25, 0.5, 0.25], 'valid')
    ab = cv2.GaussianBlur(cv2.calcHist([px], [1, 2], None, [16, 16], [64, 192, 64, 192]), (3, 3), 0).ravel()
    return np.sqrt(L / max(1e-6, L.sum())), np.sqrt(ab / max(1e-6, ab.sum()))


def features(img, kp, kc) -> dict:
    """한 사람의 부위별 색 분포. 안 보이는 부위는 뺀다"""
    ok = lambda *i: all(kc[j] >= KP_THR for j in i)  # noqa: E731
    out = {}
    if ok(LSH, RSH, LHIP, RHIP):
        ls, rs, lh, rh = (np.asarray(kp[i], np.float32) for i in (LSH, RSH, LHIP, RHIP))
        tl = float(np.hypot(*((ls + rs) / 2 - (lh + rh) / 2)))
        if tl > 10:
            c = (ls + rs + lh + rh) / 4
            half = max(0.18 * tl, float(abs(ls[0] - rs[0])) * 0.4)      # 옆모습이면 어깨 너비가 0 에 가까움
            q = [[c[0] - half, c[1] - .42 * tl], [c[0] + half, c[1] - .42 * tl], [c[0] + half, c[1] + .4 * tl], [c[0] - half, c[1] + .4 * tl]]
            out['torso'] = _hist([_warp(img, q, 24, 32)])
            w = 0.16 * tl
            arms = [_strip(img, kp[a], kp[b], w) for a, b in ((LSH, LEL), (RSH, REL), (LEL, LWR), (REL, RWR)) if ok(a, b)]
            out['arm'] = _hist(arms) if len(arms) >= 2 else None
            out['thigh'] = _hist([_strip(img, kp[a], kp[b], 1.5 * w) for a, b in ((LHIP, LKN), (RHIP, RKN)) if ok(a, b)])
            out['shin'] = _hist([_strip(img, kp[a], kp[b], 1.1 * w) for a, b in ((LKN, LAN), (RKN, RAN)) if ok(a, b)])
    return {k: v for k, v in out.items() if v is not None}


def similarity(a: dict, b: dict):
    """0~1. 몸통이 안 보이거나 겹치는 부위가 적으면 None"""
    ks = [k for k in PART_W if k in a and k in b]
    if 'torso' not in ks:
        return None
    s = sum(PART_W[k] * (0.55 * float(a[k][0] @ b[k][0]) + 0.45 * float(a[k][1] @ b[k][1])) for k in ks)
    return s / sum(PART_W[k] for k in ks)


def covered(box, others) -> bool:
    """더 앞(화면 아래)에 있는 다른 사람에게 몸통이 많이 가려졌는지"""
    x1, y1, x2, y2 = box
    y2 = y1 + 0.65 * (y2 - y1)
    area = max(1.0, (x2 - x1) * (y2 - y1))
    for o in others:
        if o is box or o[3] <= box[3]:
            continue
        iw, ih = min(x2, o[2]) - max(x1, o[0]), min(y2, o[3]) - max(y1, o[1])
        if iw > 0 and ih > 0 and iw * ih / area > 0.35:
            return True
    return False


class Identifier:
    """refs: [{'key': '선수 구분값', 'side': 'near'|'far', 'feat': features(...), 'x': m, 'y': m}] — 한 선수에 여러 개 가능"""

    def __init__(self, refs: list[dict], court_size: str = '9'):
        self.refs = [r for r in refs if r['feat'].get('torso') is not None]
        self.keys = {s: sorted({r['key'] for r in self.refs if r['side'] == s}) for s in ('near', 'far')}
        self.sigma = SIGMA[court_size]
        self.obs = []                                      # [(t, {tid: (side, x, y, 옷차림 점수 벡터 | None)})]

    def app(self, side, feat):
        ks = self.keys[side]
        v = np.full(len(ks), np.nan)
        for r in self.refs:
            if r['side'] == side:
                s = similarity(feat, r['feat'])
                if s is not None:
                    i = ks.index(r['key'])
                    v[i] = s if math.isnan(v[i]) else max(v[i], s)
        return None if np.isnan(v).all() else np.nan_to_num(v, nan=float(np.nanmin(v)))

    def observe(self, t, img, players):
        boxes = [p.box for p in players]
        row = {}
        for p in players:
            if not self.keys[p.side]:
                continue
            a = None if covered(p.box, boxes) else self.app(p.side, features(img, p.kp, p.kc))
            row[p.tid] = (p.side, p.cx, p.cy, a)
        self.obs.append((t, row))

    def _pos(self, side, x, y):
        out = []
        for k in self.keys[side]:
            d2 = min((r['x'] - x) ** 2 + (r['y'] - y) ** 2 for r in self.refs if r['key'] == k)
            out.append(max(-4.0, -d2 / (2 * self.sigma ** 2)))
        return np.array(out)

    def scores(self, t, side, people):
        """그 순간 그 코트 사람들의 (사람 × 명단) 점수표. people: [(tid, x, y)]"""
        near = [o for o in self.obs if abs(o[0] - t) <= WINDOW]
        S = np.zeros((len(people), len(self.keys[side])))
        seen = np.zeros(len(people), bool)
        for i, (tid, x, y) in enumerate(people):
            sw, sa, px, py = 0.0, 0.0, 0.0, 0.0
            sp = 0.0
            for ot, row in near:
                o = row.get(tid)
                if o is None or o[0] != side:
                    continue
                w = math.exp(-abs(ot - t) / 1.2)
                px, py, sp = px + w * o[1], py + w * o[2], sp + w
                if o[3] is not None:
                    sa, sw = sa + w * o[3], sw + w
            if sp:
                x, y = px / sp, py / sp
            S[i] = self._pos(side, x, y)
            if sw:
                a = sa / sw
                S[i] += APP_K * (a - 1.0)
                seen[i] = True
            else:
                S[i] += APP_K * -0.25                      # 옷차림을 못 본 사람: 모두에게 같은 점수
        return S, seen

    @staticmethod
    def _solve(S):
        import lap
        n, m = S.shape
        C = np.full((n, m + n), -NO_ONE)                   # 뒤쪽 n 칸 = 「명단에 없음」
        C[:, :m] = -S
        _, x, _ = lap.lapjv(C, extend_cost=True)
        x = [int(j) if j < m else -1 for j in x]
        return x, sum(S[i, j] if j >= 0 else NO_ONE for i, j in enumerate(x))

    def who(self, t, side, tid, people):
        """→ {'key', 'conf'(0~1), 'alt'(둘째 후보)} 또는 None(기준 선수가 없는 코트)"""
        if not self.keys[side] or not any(p[0] == tid for p in people):
            return None
        i = next(k for k, p in enumerate(people) if p[0] == tid)
        S, seen = self.scores(t, side, people)
        x, best = self._solve(S)
        if x[i] < 0:
            return {'key': None, 'conf': 0.0, 'alt': self.keys[side][int(S[i].argmax())]}
        S2 = S.copy()
        S2[i, x[i]] = -1e3                                 # 이 사람이 그 선수가 아니라면 전체가 얼마나 나빠지나
        x2, second = self._solve(S2)
        conf = 1 - math.exp(-max(0.0, best - second))
        if not seen[i]:
            conf *= 0.5
        return {'key': self.keys[side][x[i]], 'conf': round(conf, 2), 'alt': self.keys[side][x2[i]] if x2[i] >= 0 else None}
