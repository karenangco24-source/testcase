"""TACTIQ - Task 1 demonstration: original image -> detected braille cells, one screenshot per step.

Usage (run from the project root, the folder that contains `tactiq/`):

    python -m tactiq.visualize_preprocessing input/Ba-2HVRxI-zXw5eB.jpg
    python -m tactiq.visualize_preprocessing input --out output --limit 5

For every image it writes   output/<image name>/
    01_original.png ... 12_cell_sheet.png   one picture per processing step
    00_panel.png                            all steps on one page (good for the slide / report)
    dots.csv  cells.json  report.html       numbers + explanations (open report.html and screenshot it)
and for the whole run       output/detection_summary.csv  and  output/index.html
"""
import argparse
import csv
import glob
import html
import json
import os

import cv2
import numpy as np

from .config import CFG
from .detect import build_cells, detect_dots
from .preprocess import preprocess_file
from .translate import save_translation, translate_cells

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# What every step does - printed in report.html (the "explanation of each operation" deliverable).
EXPLAIN = [
    ("01_original", "1. Original image",
     "The input exactly as loaded. We read its width, height and channels so every later step is traceable."),
    ("02_resized", "2. Resizing",
     "Very large photos are shrunk (faster, less noise); tiny digital images are enlarged so each dot is several "
     "pixels wide. Every image ends up with a similar working size, so the same settings work for all of them."),
    ("03_grayscale", "3. Grayscale",
     "Colour does not matter for braille; only brightness does. Three colour channels become one, which makes "
     "every later step simpler and faster."),
    ("04_clahe", "4. CLAHE contrast enhancement",
     "Contrast Limited Adaptive Histogram Equalization stretches contrast inside small tiles of the image. "
     "Faint embossed dots become easier to see, and the clip limit stops it from exaggerating noise."),
    ("05_blur", "5. Gaussian blur",
     "A light blur averages out paper grain and camera noise, so each dot becomes one smooth blob "
     "instead of many speckles."),
    ("06_background", "6a. Background estimation",
     "A very strong blur removes the dots completely and leaves only the slowly changing paper brightness "
     "(lighting gradients, shadows). This is our estimate of 'the paper without dots'."),
    ("07_subtracted", "6b. Background subtraction",
     "image - background. Plain paper becomes black (0); only places that differ locally from the paper, "
     "the dots, stay bright. Uneven lighting no longer matters."),
    ("08_threshold", "7a. Thresholding",
     "Otsu's method picks a cut-off automatically; pixels above it become white (possible dot), the rest black. "
     "The cut-off is lowered a little (thr_scale) so weak dots are not lost."),
    ("09_morphology", "7b. Morphological opening",
     "Erosion followed by dilation deletes isolated specks smaller than a dot and keeps the real dot blobs "
     "almost unchanged."),
    ("10_dots", "8. Dot detection",
     "Each white blob is measured (area, width, height). Blobs that are too small, too large or too elongated are "
     "rejected. The remaining blobs are dots; the cross marks the centre. Colour of the ring = confidence "
     "(purple = low, yellow = high)."),
    ("11_cells", "9a. Cell construction",
     "Dots are grouped into 2x3 braille cells: the page skew is corrected, the dot spacing / cell pitch / line "
     "pitch are measured, and every dot is snapped to a text line, a cell column and one of the six positions. "
     "Boxes are the cell boundaries."),
    ("12_cell_sheet", "9b. Six-dot positions",
     "The first cells cut out of the page. Next to each crop the 2x3 template shows which of the dots "
     "1-6 are raised (filled) and which are empty (hollow)."),
]


# ------------------------------------------------------------------ small drawing helpers
def _bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()


def _banner(img, text, height=44):
    """Put a title strip above an image."""
    img = _bgr(img)
    bar = np.full((height, img.shape[1], 3), 32, np.uint8)
    cv2.putText(bar, text, (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def _write(path, img):
    cv2.imwrite(path, img)
    return path


def _conf_color(c):
    """confidence 0..1 -> BGR colour (viridis: purple = low, yellow = high)."""
    v = np.uint8([[int(np.clip(c, 0, 1) * 255)]])
    b, g, r = cv2.applyColorMap(v, cv2.COLORMAP_VIRIDIS)[0, 0]
    return int(b), int(g), int(r)


def draw_dots(img_bgr, dots):
    out = img_bgr.copy()
    for (x, y), r, c in zip(dots.xy, dots.radius, dots.conf):
        col = _conf_color(c)
        cv2.circle(out, (int(x), int(y)), max(4, int(r) + 4), col, 2, cv2.LINE_AA)
        cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, max(6, int(r)), 1, cv2.LINE_AA)
    return out


def draw_cells(img_bgr, cells, d):
    out = img_bgr.copy()
    thick = max(2, int(round(d / 14)))
    for c in cells:
        cv2.polylines(out, [c.box.astype(np.int32).reshape(-1, 1, 2)], True, (255, 120, 0), thick, cv2.LINE_AA)
        for s, (x, y) in enumerate(c.slot_xy):
            raised = (s + 1) in c.dots
            cv2.circle(out, (int(x), int(y)), max(3, int(d / 6)), (0, 0, 255) if raised else (160, 160, 160),
                       -1 if raised else 1, cv2.LINE_AA)
    return out


def make_cell_sheet(img_bgr, cells, d, n=24, cols=6):
    """First n cells: crop of the page + the 2x3 six-dot template (filled = raised)."""
    if not cells:
        return np.full((100, 400, 3), 255, np.uint8)
    tile_w, tile_h = 150, 190
    tiles = []
    for c in cells[:n]:
        xs, ys = c.box[:, 0], c.box[:, 1]
        pad = d * 0.4
        x0, x1 = int(max(0, xs.min() - pad)), int(min(img_bgr.shape[1], xs.max() + pad))
        y0, y1 = int(max(0, ys.min() - pad)), int(min(img_bgr.shape[0], ys.max() + pad))
        crop = img_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        ch, cw = crop.shape[:2]
        k = min(tile_w / cw, 120 / ch)                       # keep the aspect ratio (no stretching)
        crop = cv2.resize(crop, (max(1, int(cw * k)), max(1, int(ch * k))), interpolation=cv2.INTER_CUBIC)
        tile = np.full((tile_h, tile_w, 3), 255, np.uint8)
        ox, oy = (tile_w - crop.shape[1]) // 2, (120 - crop.shape[0]) // 2
        tile[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        # six-dot template under the crop
        for s in range(6):
            cx = 40 + (s // 3) * 30
            cy = 128 + (s % 3) * 17
            raised = (s + 1) in c.dots
            cv2.circle(tile, (cx, cy), 6, (0, 0, 200) if raised else (150, 150, 150), -1 if raised else 1, cv2.LINE_AA)
        cv2.putText(tile, "dots " + ("".join(map(str, c.dots)) or "-"), (88, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(tile, f"#{c.id}  conf {c.conf:.2f}", (6, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (60, 60, 60), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (200, 200, 200), 1)
        tiles.append(tile)
    while len(tiles) % cols:
        tiles.append(np.full((tile_h, tile_w, 3), 255, np.uint8))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def make_panel(named_images, cols=3, tile_w=520):
    tiles = []
    for title, im in named_images:
        im = _bgr(im)
        h, w = im.shape[:2]
        im = cv2.resize(im, (tile_w, int(h * tile_w / w)), interpolation=cv2.INTER_AREA)
        tiles.append(_banner(im, title, 34))
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


# ------------------------------------------------------------------ one image
def process(path, out_root, cfg=CFG):
    stem = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(out_root, stem)
    os.makedirs(out, exist_ok=True)

    prep = preprocess_file(path, cfg)                  # steps 1-7
    dots = detect_dots(prep, cfg)                      # step 8
    cells, grid = build_cells(dots, prep, cfg)         # step 9
    s, work = prep.scale, prep.work_bgr
    d = max(grid["d"], 6.0)
    original = cv2.imread(path, cv2.IMREAD_COLOR)
    info = prep.info

    imgs = {
        "01_original": original,
        "02_resized": work,
        "03_grayscale": prep.steps["grayscale"],
        "04_clahe": prep.steps["clahe"],
        "05_blur": prep.steps["blur"],
        "06_background": prep.steps["background"],
        "07_subtracted": prep.steps["subtracted"],
        "08_threshold": prep.steps["threshold"],
        "09_morphology": prep.steps["morphology"],
        "10_dots": draw_dots(work, dots),
        "11_cells": draw_cells(work, cells, d),
        "12_cell_sheet": make_cell_sheet(work, cells, d),
    }
    for name, im in imgs.items():
        _write(os.path.join(out, name + ".png"), im)

    titles = {k: t for k, t, _ in EXPLAIN}
    panel_items = [(titles[k], imgs[k]) for k in titles if k != "12_cell_sheet"]
    _write(os.path.join(out, "00_panel.png"), make_panel(panel_items))

    # dots.csv (one row per dot, original-image pixels) -------------------------------------------
    with open(os.path.join(out, "dots.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dot_id", "x_original", "y_original", "area_px", "confidence"])
        for i, ((x, y), a, c) in enumerate(zip(dots.xy, dots.area, dots.conf)):
            w.writerow([i, round(x / s, 1), round(y / s, 1), int(a), round(float(c), 3)])

    # cells.json (hand-off to Task 2 translator and Task 3 verification) --------------------------
    cells_json = [{
        "id": c.id, "line": c.line, "col": c.col, "dots": list(c.dots), "unicode": c.unicode,
        "confidence": round(c.conf, 3), "slot_confidence": [round(v, 3) for v in c.slot_conf],
        "center": [round(c.center[0] / s, 1), round(c.center[1] / s, 1)],
        "box": [[round(px / s, 1), round(py / s, 1)] for px, py in c.box.tolist()],
    } for c in cells]
    with open(os.path.join(out, "cells.json"), "w", encoding="utf-8") as f:
        json.dump({"image": os.path.basename(path), "image_info": info, "grid": grid,
                   "settings_stamp": cfg.stamp(), "cells": cells_json}, f, indent=1)

    # translation (Task 2): independent UEB Grade 2 translator, no Liblouis ---------------------
    words, text_lines = translate_cells(cells)
    save_translation(out, cells, words, text_lines)

    n_lines = len({c.line for c in cells})
    summary = {
        "image": os.path.basename(path),
        "original_size": f"{info['width']}x{info['height']}",
        "working_size": f"{info['work_width']}x{info['work_height']}",
        "scale": info["scale"], "dot_type": info["polarity"],
        "blobs_found": dots.raw_blobs, "blobs_rejected": dots.rejected,
        "dots_detected": len(dots.xy), "specks_removed": grid["specks_removed"],
        "mean_dot_confidence": round(float(dots.conf.mean()), 3) if len(dots.conf) else 0.0,
        "min_dot_confidence": round(float(dots.conf.min()), 3) if len(dots.conf) else 0.0,
        "text_lines": n_lines, "cells_detected": len(cells),
        "page_skew_deg": round(grid["skew"], 2),
        "translated_text": " / ".join(text_lines),
        "words_flagged_by_rules": sum(1 for w in words if not w.valid),
    }
    _write_report(out, stem, summary, cfg)
    return summary


# ------------------------------------------------------------------ HTML report
CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1a1a1a}
h1{font-size:24px}h2{font-size:18px;margin:28px 0 6px}img{max-width:100%;border:1px solid #ccc}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #bbb;padding:5px 10px;text-align:left;font-size:14px}
th{background:#eee}.note{color:#555;font-size:14px}"""


def _write_report(out, stem, sm, cfg):
    rows = "".join(f"<tr><th>{html.escape(k.replace('_', ' '))}</th><td>{html.escape(str(v))}</td></tr>"
                   for k, v in sm.items())
    steps = ""
    for key, title, text in EXPLAIN:
        steps += (f"<h2>{html.escape(title)}</h2><p class='note'>{html.escape(text)}</p>"
                  f"<img src='{key}.png' alt='{html.escape(title)}'>")
    doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>TACTIQ Task 1 - {html.escape(stem)}</title>"
           f"<style>{CSS}</style></head><body><h1>TACTIQ Task 1: preprocessing and detection</h1>"
           f"<p class='note'>Image: <b>{html.escape(sm['image'])}</b> &middot; settings fingerprint "
           f"{cfg.stamp()}</p><h2>Detection results</h2><table>{rows}</table>"
           f"<h2>All steps on one page</h2><img src='00_panel.png'>{steps}"
           f"<p class='note'>Files: dots.csv (every dot with confidence), cells.json (every cell with its "
           f"dot numbers).</p></body></html>")
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as f:
        f.write(doc)


# ------------------------------------------------------------------ whole run
def _gather(path):
    if os.path.isdir(path):
        return sorted(p for p in glob.glob(os.path.join(path, "*")) if p.lower().endswith(EXTS))
    return [path]


def main():
    ap = argparse.ArgumentParser(description="TACTIQ Task 1: step-by-step preprocessing + detection demo")
    ap.add_argument("path", help="an image, or a folder of images")
    ap.add_argument("--out", default="output", help="output folder (default: output)")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N images")
    a = ap.parse_args()

    files = _gather(a.path)
    if a.limit:
        files = files[:a.limit]
    if not files:
        raise SystemExit("no images found at: " + a.path)
    os.makedirs(a.out, exist_ok=True)

    summaries = []
    for i, p in enumerate(files, 1):
        sm = process(p, a.out)
        summaries.append(sm)
        print(f"[{i}/{len(files)}] {sm['image']}: {sm['dots_detected']} dots, "
              f"{sm['cells_detected']} cells in {sm['text_lines']} lines")

    keys = list(summaries[0].keys())
    with open(os.path.join(a.out, "detection_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summaries)

    head = "".join(f"<th>{html.escape(k.replace('_', ' '))}</th>" for k in keys)
    body = ""
    for sm in summaries:
        stem = os.path.splitext(sm["image"])[0]
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in sm.values())
        body += f"<tr>{cells}<td><a href='{html.escape(stem)}/report.html'>report</a></td></tr>"
    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><html><head><meta charset='utf-8'><title>TACTIQ Task 1</title>"
                f"<style>{CSS}body{{max-width:none}}</style></head><body><h1>TACTIQ Task 1: detection summary</h1>"
                f"<table><tr>{head}<th>link</th></tr>{body}</table></body></html>")
    print("done ->", os.path.abspath(a.out))


if __name__ == "__main__":
    main()