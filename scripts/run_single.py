"""Satu gambar -> panel. Contoh: python scripts/run_single.py data/raw/terkontrol_sedang_01.jpg [--show]"""
import _path  # noqa
import argparse
import cv2
from config import OUT_DIR
from src.pipeline import run_pipeline
from src.visualize import make_panel

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--show", action="store_true", help="tampilkan jendela hasil")
ap.add_argument("--otsu", action="store_true", help="pakai ambang Otsu untuk kanal V")
a = ap.parse_args()

res = run_pipeline(a.image, {"use_otsu": a.otsu})
(OUT_DIR / "panels").mkdir(parents=True, exist_ok=True)
out = OUT_DIR / "panels" / f"{res['name']}_panel.png"
cv2.imwrite(str(out), make_panel(res))
print(f"{res['name']}: boba={res['area_boba']} px, minuman={res['area_beverage']} px, "
      f"rasio={res['ratio_pct']:.2f}% (T_V={res['t_v_used']})")
print("Panel disimpan:", out)
if a.show:
    cv2.imshow("panel", make_panel(res)); cv2.waitKey(0); cv2.destroyAllWindows()
