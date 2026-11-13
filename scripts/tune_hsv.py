"""Kalibrasi parameter dengan trackbar. Contoh: python scripts/tune_hsv.py data/raw/terkontrol_sedang_01.jpg
Tombol: [s] cetak nilai parameter, [q] keluar. Butuh jendela GUI (opencv-python, bukan headless)."""
import _path  # noqa
import sys
import cv2
from config import DEFAULTS
from src.pipeline import run_pipeline
from src.visualize import make_panel

if len(sys.argv) < 2:
    raise SystemExit("Pemakaian: python scripts/tune_hsv.py <gambar>")
path = sys.argv[1]
win = "tune_hsv  [s]=cetak  [q]=keluar"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
nop = lambda _v: None
cv2.createTrackbar("T_S", win, DEFAULTS["t_s"], 255, nop)
cv2.createTrackbar("T_V", win, DEFAULTS["t_v"], 255, nop)
cv2.createTrackbar("open_k", win, DEFAULTS["open_k"], 15, nop)
cv2.createTrackbar("close_k", win, DEFAULTS["close_k"], 25, nop)

while True:
    p = {"t_s": cv2.getTrackbarPos("T_S", win), "t_v": cv2.getTrackbarPos("T_V", win),
         "open_k": max(cv2.getTrackbarPos("open_k", win) | 1, 1),
         "close_k": max(cv2.getTrackbarPos("close_k", win) | 1, 1)}
    res = run_pipeline(path, p)
    panel = make_panel(res)
    scale = min(1.0, 1500 / panel.shape[1])
    cv2.imshow(win, cv2.resize(panel, None, fx=scale, fy=scale))
    k = cv2.waitKey(80) & 0xFF
    if k == ord("s"):
        print(p, f"-> rasio {res['ratio_pct']:.2f}%")
    elif k in (ord("q"), 27):
        break
cv2.destroyAllWindows()
print("Salin nilai akhir ke config.py (DEFAULTS).")
