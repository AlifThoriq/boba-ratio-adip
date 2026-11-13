"""Menyambung semua tahap. run_pipeline() mengembalikan semua hasil antara dan rasio."""
from pathlib import Path

from config import DEFAULTS
from src.preprocess import load_and_resize, blur_and_hsv
from src.segment_liquid import beverage_mask
from src.segment_boba import threshold_boba, otsu_threshold_v
from src.morphology import clean_mask
from src.measure import final_boba_mask, area_ratio


def run_pipeline(image_path, params=None):
    p = {**DEFAULTS, **(params or {})}
    img = load_and_resize(image_path, p["work_height"])
    _, hsv = blur_and_hsv(img, p["blur_ksize"])

    bev = beverage_mask(hsv, p["t_s"], p["t_v"], p["bev_open_k"])
    t_v = otsu_threshold_v(hsv[:, :, 2], bev) if p["use_otsu"] else p["t_v"]
    binary = threshold_boba(hsv, bev, t_v)
    morph = clean_mask(binary, p["open_k"], p["close_k"], p["hole_max_area"])
    boba, contours = final_boba_mask(morph, p["min_contour_area"])
    a_boba, a_bev, ratio = area_ratio(boba, bev)

    return {
        "name": Path(image_path).stem, "img": img, "hsv": hsv,
        "bev_mask": bev, "binary": binary, "morph": morph,
        "boba_mask": boba, "contours": contours,
        "area_boba": a_boba, "area_beverage": a_bev, "ratio_pct": ratio, "t_v_used": t_v,
    }
