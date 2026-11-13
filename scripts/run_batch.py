"""Semua gambar di data/raw -> panel, mask, dan outputs/results.csv."""
import _path  # noqa
import argparse
import cv2
import pandas as pd
from config import RAW_DIR, OUT_DIR, IMAGE_EXTS
from src.pipeline import run_pipeline
from src.visualize import make_panel

ap = argparse.ArgumentParser()
ap.add_argument("--otsu", action="store_true")
a = ap.parse_args()

(OUT_DIR / "panels").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)
files = sorted(p for p in RAW_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
if not files:
    raise SystemExit(f"Tidak ada gambar di {RAW_DIR}. Taruh foto di sana (atau jalankan scripts/make_demo_data.py).")

rows = []
for f in files:
    r = run_pipeline(f, {"use_otsu": a.otsu})
    cv2.imwrite(str(OUT_DIR / "panels" / f"{r['name']}_panel.png"), make_panel(r))
    cv2.imwrite(str(OUT_DIR / "masks" / f"{r['name']}_boba.png"), r["boba_mask"])
    cv2.imwrite(str(OUT_DIR / "masks" / f"{r['name']}_beverage.png"), r["bev_mask"])
    rows.append({"name": r["name"], "area_boba_px": r["area_boba"], "area_beverage_px": r["area_beverage"],
                 "ratio_pct": round(r["ratio_pct"], 3), "t_v_used": r["t_v_used"]})
    print(f"{r['name']:28s} rasio = {r['ratio_pct']:6.2f}%")

pd.DataFrame(rows).to_csv(OUT_DIR / "results.csv", index=False)
print(f"\nSelesai: {len(rows)} gambar. Hasil: {OUT_DIR / 'results.csv'}")
