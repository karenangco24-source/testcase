"""TACTIQ - Task 1, Steps 1-7: image preprocessing.

Each step is its own small function so it can be explained, run and screenshotted on its own.
`preprocess()` runs them in order and keeps every intermediate image in `Prep.steps`.

    1 load -> 2 resize -> 3 grayscale -> 4 CLAHE -> 5 Gaussian blur
      -> 6 background estimation + subtraction -> 7 threshold + morphology
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


# --------------------------------------------------------------------------- Step 1
def load_image(path):
    """Load the original image (colour, BGR). Returns (image, info dict with its dimensions)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    h, w = img.shape[:2]
    return img, {"width": w, "height": h, "channels": img.shape[2], "megapixels": round(h * w / 1e6, 2)}


# --------------------------------------------------------------------------- Step 2
def resize_if_needed(img, cfg):
    """Shrink very large photos (speed) or enlarge tiny digital images (so a dot is several pixels wide).
    Returns (resized image, scale factor). scale == 1.0 means nothing was changed."""
    h, w = img.shape[:2]
    longest = max(h, w)
    scale = 1.0
    if longest > cfg.max_side:
        scale = cfg.max_side / longest
    elif longest < cfg.min_side:
        scale = cfg.min_side / longest
    if scale == 1.0:
        return img, 1.0
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=interp), scale


# --------------------------------------------------------------------------- Step 3
def to_gray(img_bgr):
    """Colour carries no braille information; one brightness channel is enough."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr


# --------------------------------------------------------------------------- Step 4
def apply_clahe(gray, cfg):
    """Contrast Limited Adaptive Histogram Equalization: boosts contrast tile by tile,
    so faint embossed dots show up even where the lighting is uneven."""
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(cfg.clahe_grid, cfg.clahe_grid))
    return clahe.apply(gray)


# --------------------------------------------------------------------------- Step 5
def apply_blur(gray, cfg):
    """Gaussian blur averages away paper grain and camera noise so each dot becomes one smooth bump."""
    return cv2.GaussianBlur(gray, (0, 0), cfg.blur_sigma)


# --------------------------------------------------------------------------- Step 6
def estimate_background(gray, cfg):
    """Background = the same image blurred so much that the dots disappear and only the slowly
    changing paper brightness (shadows, lighting gradient) remains."""
    sigma = max(cfg.bg_sigma_min, cfg.bg_sigma_frac * max(gray.shape))
    return cv2.GaussianBlur(gray, (0, 0), sigma)


def subtract_background(gray, bg, cfg):
    """image - background = only what is locally different from the paper = the dots.
    Returns (response, polarity, response_for_display). Response is a float image, 0 on plain paper."""
    diff = gray.astype(np.float32) - bg.astype(np.float32)
    polarity = cfg.dot_polarity
    if polarity == "auto":
        lo = -float(np.percentile(diff, 0.5))      # strength of the darkest outliers
        hi = float(np.percentile(diff, 99.5))      # strength of the brightest outliers
        polarity = "dark" if lo > hi else "light"
    resp = np.clip(-diff if polarity == "dark" else diff, 0, None)
    top = max(float(np.percentile(resp, 99.9)), 1e-6)
    shown = np.clip(resp / top * 255, 0, 255).astype(np.uint8)     # 8-bit version we can display/threshold
    return resp, polarity, shown


# --------------------------------------------------------------------------- Step 7
def threshold_response(shown, cfg):
    """Otsu picks a cut-off automatically; thr_scale lowers it a little so weak dots survive.
    Returns (binary image 0/255, the cut-off value used)."""
    t, _ = cv2.threshold(shown, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cut = t * cfg.thr_scale
    return ((shown > cut).astype(np.uint8)) * 255, float(cut)


def clean_morphology(binary, cfg):
    """Morphological OPENING (erode then dilate) deletes specks smaller than the kernel and keeps real dots."""
    k = np.ones((cfg.morph_kernel, cfg.morph_kernel), np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)


# --------------------------------------------------------------------------- everything
@dataclass
class Prep:
    work_bgr: np.ndarray            # colour image at working size (all overlays are drawn on this)
    gray: np.ndarray                # after CLAHE + blur
    resp: np.ndarray                # background-subtracted response (float)
    binary: np.ndarray              # final cleaned binary mask (0/255)
    scale: float                    # working size / original size
    polarity: str                   # "light" or "dark" dots
    info: dict = field(default_factory=dict)
    steps: dict = field(default_factory=dict)    # name -> image, in processing order


def preprocess(img_bgr, cfg, info=None) -> Prep:
    """Run Steps 2-7 on an already loaded image."""
    steps = {}
    work, scale = resize_if_needed(img_bgr, cfg)                         # 2
    steps["resized"] = work
    gray0 = to_gray(work)                                                # 3
    steps["grayscale"] = gray0
    enhanced = apply_clahe(gray0, cfg)                                   # 4
    steps["clahe"] = enhanced
    blurred = apply_blur(enhanced, cfg)                                  # 5
    steps["blur"] = blurred
    bg = estimate_background(blurred, cfg)                               # 6
    steps["background"] = bg
    resp, polarity, shown = subtract_background(blurred, bg, cfg)
    steps["subtracted"] = shown
    raw_bin, cut = threshold_response(shown, cfg)                        # 7
    steps["threshold"] = raw_bin
    binary = clean_morphology(raw_bin, cfg)
    steps["morphology"] = binary
    info = dict(info or {})
    info.update({"scale": round(scale, 4), "work_width": work.shape[1], "work_height": work.shape[0],
                 "polarity": polarity, "threshold_cutoff": round(cut, 1)})
    return Prep(work_bgr=work, gray=blurred, resp=resp, binary=binary, scale=scale,
                polarity=polarity, info=info, steps=steps)


def preprocess_file(path, cfg) -> Prep:
    """Step 1 + Steps 2-7 for one image file."""
    img, info = load_image(path)
    return preprocess(img, cfg, info)