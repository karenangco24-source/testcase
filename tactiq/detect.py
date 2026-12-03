"""TACTIQ - Task 1, Steps 8-9: dot detection and braille-cell construction.

Step 8  detect_dots()   - find every dot in the cleaned binary mask and give it a confidence (0..1).
Step 9  build_cells()   - group the dots into 2x3 braille cells and decide which of the six
                          positions (dots 1-6) are raised.

Six-dot numbering used everywhere in TACTIQ:

        1 o o 4
        2 o o 5
        3 o o 6
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .models import Cell


# --------------------------------------------------------------------------- Step 8
@dataclass
class Dots:
    xy: np.ndarray        # (N, 2) dot centres (x, y) at working-image size
    conf: np.ndarray      # (N,)   confidence of each dot, 0..1
    area: np.ndarray      # (N,)   blob area in pixels
    radius: np.ndarray    # (N,)   equivalent radius, used for drawing
    ref_peak: float       # typical dot strength, used to judge the "empty" slots later
    raw_blobs: int = 0    # blobs found before any filtering
    rejected: int = 0     # blobs thrown out (too small / too big / too long / odd size)


def _empty_dots(raw=0):
    z = np.zeros(0)
    return Dots(np.zeros((0, 2)), z, z, z, 1.0, raw, raw)


def detect_dots(prep, cfg) -> Dots:
    """Connected components on the cleaned binary mask = candidate dots.
    Blobs with a dot-like size/shape are kept; each gets a confidence from four measurements:
      contrast (50%)  how strongly it stands out of the paper, compared with a typical dot
      size     (25%)  how close its area is to the typical dot area
      shape    (25%)  roundness: width/height ratio and how well it fills its bounding box
    """
    resp = prep.resp
    n, lab, stats, cent = cv2.connectedComponentsWithStats(prep.binary, connectivity=8)
    H, W = prep.binary.shape
    rows = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < cfg.min_dot_area or a > cfg.max_dot_area_frac * H * W:
            continue
        if max(w, h) / max(1, min(w, h)) > cfg.max_aspect:
            continue
        m = lab[y:y + h, x:x + w] == i
        vals = resp[y:y + h, x:x + w][m]
        rows.append((cent[i][0], cent[i][1], a, w, h, vals.mean(), vals.max()))
    if len(rows) < 6:
        return _empty_dots(n - 1)

    arr = np.array(rows, dtype=np.float64)
    med_area = np.median(arr[:, 2])
    arr = arr[(arr[:, 2] >= cfg.area_band[0] * med_area) & (arr[:, 2] <= cfg.area_band[1] * med_area)]
    med_area = np.median(arr[:, 2])
    ref_mean = np.median(arr[:, 5])
    ref_peak = float(np.median(arr[:, 6]))

    contrast = np.clip(arr[:, 5] / ref_mean, 0, 1)
    size = np.clip(np.minimum(arr[:, 2] / med_area, med_area / arr[:, 2]), 0, 1)
    aspect = np.clip(np.minimum(arr[:, 3], arr[:, 4]) / np.maximum(arr[:, 3], arr[:, 4]), 0, 1)
    fill = np.clip(arr[:, 2] / (arr[:, 3] * arr[:, 4]) / 0.785, 0, 1)
    conf = 0.5 * contrast + 0.25 * size + 0.25 * aspect * fill
    radius = np.sqrt(arr[:, 2] / np.pi)
    return Dots(arr[:, :2], conf, arr[:, 2], radius, ref_peak, n - 1, (n - 1) - len(arr))


# --------------------------------------------------------------------------- Step 9 helpers
def _nn_pitch(pts):
    n = len(pts)
    out = np.empty(n)
    for s in range(0, n, 500):
        D = np.linalg.norm(pts[s:s + 500, None, :] - pts[None, :, :], axis=2)
        D[np.arange(D.shape[0]), np.arange(s, s + D.shape[0])] = np.inf
        out[s:s + 500] = D.min(axis=1)
    return float(np.median(out))


def _cluster_keep(pts, link, min_size):
    """Group dots whose distance is <= link; keep only groups with at least min_size dots."""
    n = len(pts)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    buckets = {}
    for i, (x, y) in enumerate(pts):
        buckets.setdefault((int(x // link), int(y // link)), []).append(i)
    for (bx, by), ids in buckets.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((bx + dx, by + dy), []):
                    for i in ids:
                        if i < j and np.hypot(*(pts[i] - pts[j])) <= link:
                            parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(n)])
    uniq, counts = np.unique(roots, return_counts=True)
    size = dict(zip(uniq.tolist(), counts.tolist()))
    return np.array([size[r] >= min_size for r in roots.tolist()])


def _rot(pts, ang_deg, c):
    a = np.deg2rad(ang_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (pts - c) @ R.T + c


def _skew(pts, d, c):
    """Coarse projection-profile search, then refine by fitting slopes of individual dot rows."""
    def score(a):
        y = _rot(pts, a, c)[:, 1]
        h, _ = np.histogram(y, bins=max(8, int((y.max() - y.min()) / (d / 3)) + 1))
        return float((h.astype(float) ** 2).sum())
    ang = float(max(np.arange(-6, 6.01, 0.25), key=score))
    for _ in range(3):
        q = _rot(pts, ang, c)
        order = np.argsort(q[:, 1])
        groups, cur = [], [order[0]]
        for a, b in zip(order[:-1], order[1:]):
            if q[b, 1] - q[a, 1] > 0.5 * d:
                groups.append(cur); cur = []
            cur.append(b)
        groups.append(cur)
        slopes = []
        for g in groups:
            if len(g) >= 8 and np.ptp(q[g, 0]) > 6 * d:
                slopes.append(np.polyfit(q[g, 0], q[g, 1], 1)[0])
        if not slopes:
            break
        ang -= float(np.degrees(np.arctan(np.median(slopes))))
    return ang


def _period(vals, lo, hi, steps=1500):
    Ps = np.linspace(lo, hi, steps)
    sc = np.array([abs(np.exp(2j * np.pi * vals / P).sum()) for P in Ps])
    return float(Ps[sc.argmax()])


def _phase(vals, period, marks, d, around=None, span=None):
    """Offset o (vals ~ o + k*period + mark) that best explains vals. Search the full
    period, or +-span around `around`."""
    if around is None:
        cands = np.arange(0, period, d / 20)
    else:
        cands = around + np.arange(-span, span + 1e-9, d / 20)
    mk = np.array(list(marks) + [period])
    phi = (vals[None, :] - cands[:, None]) % period
    dist = np.abs(phi[:, :, None] - mk[None, None, :]).min(axis=2)
    cost = np.minimum(dist, d).sum(axis=1)
    return float(cands[cost.argmin()])


def _local_peak(resp, x, y, rad):
    xi, yi, r = int(round(x)), int(round(y)), max(1, int(round(rad)))
    H, W = resp.shape
    x0, x1, y0, y1 = max(0, xi - r), min(W, xi + r + 1), max(0, yi - r), min(H, yi + r + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(resp[y0:y1, x0:x1].max())


# --------------------------------------------------------------------------- Step 9
def build_cells(dots: Dots, prep, cfg):
    """Group dots into braille cells. Returns (cells, grid_info).

    1. drop detached specks          (groups of < min_cluster_dots dots)
    2. estimate page skew            (rotate so text lines are horizontal)
    3. estimate dot spacing d, cell pitch P (cell to cell) and line pitch L (line to line)
    4. snap every dot to (text line, cell column, one of 6 slots)
    5. each cell keeps its own six slots: raised dots from detection, empty slots re-checked
       in the response image so every slot gets a confidence
    """
    empty_info = {"d": 0, "P": 0, "L": 0, "skew": 0, "dots_used": 0, "specks_removed": 0}
    pts = dots.xy
    if len(pts) < 6:
        return [], empty_info
    d0 = _nn_pitch(pts)
    keep = _cluster_keep(pts, cfg.isolated_dot_factor * d0, cfg.min_cluster_dots)
    removed = 0
    if keep.sum() >= 6:
        removed = int((~keep).sum())
        dots = Dots(dots.xy[keep], dots.conf[keep], dots.area[keep], dots.radius[keep],
                    dots.ref_peak, dots.raw_blobs, dots.rejected)
        pts = dots.xy
    H, W = prep.resp.shape
    c = np.array([W / 2, H / 2])

    d = _nn_pitch(pts)
    skew = _skew(pts, d, c)
    q = _rot(pts, skew, c)
    x, y = q[:, 0], q[:, 1]

    P = _period(x, 1.9 * d, 3.0 * d)
    span_y = y.max() - y.min()
    L = _period(y, 3.0 * d, 5.5 * d) if span_y > 4.5 * d else 4.0 * d

    x0g = _phase(x, P, (0, d), d)
    y0g = _phase(y, L, (0, d, 2 * d), d)

    line_idx = np.round((y - y0g - d) / L).astype(int)
    line_ids = sorted(set(line_idx.tolist()))

    cells_raw = {}
    prev_x0, prev_y0, prev_j = x0g, None, None
    for j in line_ids:
        sel = np.where(line_idx == j)[0]
        y0e = y0g + j * L if prev_y0 is None else prev_y0 + (j - prev_j) * L
        y0 = _phase(y[sel], 1e9, (0, d, 2 * d), d, around=y0e, span=0.5 * d)
        x0 = _phase(x[sel], P, (0, d), d, around=prev_x0, span=0.5 * d)
        prev_x0, prev_y0, prev_j = x0, y0, j
        for i in sel:
            u = x[i] - x0
            k = int(np.floor((u + (P - d) / 2) / P))
            side = 0 if (u - k * P) < d / 2 else 1
            v = y[i] - y0
            row = int(np.clip(np.round(v / d), 0, 2))
            slot = side * 3 + row                      # 0..5  ->  dot 1..6
            rec = cells_raw.setdefault((j, k), {"slots": {}, "org": []})
            rec["slots"].setdefault(slot, []).append(float(dots.conf[i]))
            rec["org"].append((x[i] - side * d, y[i] - row * d))

    cells = []
    line_rank = {j: n for n, j in enumerate(sorted({jk[0] for jk in cells_raw}))}
    col_min = min(jk[1] for jk in cells_raw)
    for (j, k) in sorted(cells_raw, key=lambda t: (t[0], t[1])):
        slots = cells_raw[(j, k)]["slots"]
        xl, yl = np.median(np.array(cells_raw[(j, k)]["org"]), axis=0)   # this cell's own top-left dot
        slot_conf, slot_pts = [], []
        for s in range(6):
            sx = xl + (s // 3) * d
            sy = yl + (s % 3) * d
            px, py = _rot(np.array([[sx, sy]]), -skew, c)[0]
            slot_pts.append((float(px), float(py)))
            if s in slots:
                slot_conf.append(float(max(slots[s])))
            else:                                       # empty slot: how sure are we that it is really empty?
                p = _local_peak(prep.resp, px, py, 0.3 * d) / max(dots.ref_peak, 1e-6)
                slot_conf.append(float(1.0 - np.clip(p / cfg.absence_scale, 0, 1)))
        box_d = np.array([[xl - 0.5 * d, yl - 0.5 * d], [xl + 1.5 * d, yl - 0.5 * d],
                          [xl + 1.5 * d, yl + 2.5 * d], [xl - 0.5 * d, yl + 2.5 * d]])
        box = _rot(box_d, -skew, c)
        ctr = _rot(np.array([[xl + 0.5 * d, yl + d]]), -skew, c)[0]
        cells.append(Cell(id=len(cells), line=line_rank[j], col=k - col_min,
                          dots=tuple(sorted(s + 1 for s in slots)),
                          conf=float(min(slot_conf)), slot_conf=slot_conf,
                          box=box, center=(float(ctr[0]), float(ctr[1])), slot_xy=slot_pts))
    info = {"d": float(d), "P": float(P), "L": float(L), "skew": float(skew),
            "dots_used": int(len(pts)), "specks_removed": removed}
    return cells, info