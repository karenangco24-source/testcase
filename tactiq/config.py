"""TACTIQ - Task 1 settings (image processing only).

Every image goes through the SAME settings, so results are reproducible and the
instructor can see exactly which number controls which step.
Members 2 and 3 will add their own settings (UEB, confidence threshold, colours...) below.
"""
import hashlib
import json
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Config:
    # ---- Step 2: resizing -------------------------------------------------
    max_side: int = 2400          # shrink photos whose longest side is bigger than this
    min_side: int = 900           # enlarge tiny digital images whose longest side is smaller

    # ---- Step 4: CLAHE contrast enhancement ------------------------------
    clahe_clip: float = 2.0       # contrast limit (higher = stronger contrast)
    clahe_grid: int = 8           # image is split into grid x grid tiles

    # ---- Step 5: Gaussian blur -------------------------------------------
    blur_sigma: float = 1.2       # noise smoothing strength

    # ---- Step 6: background estimation & subtraction ---------------------
    bg_sigma_frac: float = 0.02   # background blur sigma = this fraction of the longest side
    bg_sigma_min: float = 15.0
    dot_polarity: str = "auto"    # "auto" | "light" | "dark"  (embossed dots are usually lighter)

    # ---- Step 7: thresholding + morphology -------------------------------
    thr_scale: float = 0.6        # final threshold = Otsu threshold x this value
    morph_kernel: int = 2         # opening kernel size (removes 1-2 pixel specks)

    # ---- Step 8: dot detection -------------------------------------------
    min_dot_area: int = 6
    max_dot_area_frac: float = 0.002   # a blob bigger than this share of the image is not a dot
    max_aspect: float = 2.5            # elongated blobs are not dots
    area_band: tuple = (0.2, 3.0)      # keep blobs between 0.2x and 3x the median dot area
    absence_scale: float = 0.5         # how strong a response must be to count as a dot in an empty slot

    # ---- Step 9: grouping dots into cells --------------------------------
    isolated_dot_factor: float = 6.0   # dots farther than this many dot-spacings are not in the text body
    min_cluster_dots: int = 4          # smaller detached groups are paper specks, not braille

    def stamp(self) -> str:
        """Short fingerprint of the settings, printed on reports as evidence."""
        blob = json.dumps(asdict(self), sort_keys=True, default=str).encode()
        return hashlib.sha1(blob).hexdigest()[:10]


CFG = Config()