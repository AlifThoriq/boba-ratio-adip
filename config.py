"""Semua parameter pipeline ada di sini. Ubah di file ini (atau lewat scripts/tune_hsv.py)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"            # foto asli
GT_DIR = ROOT / "data" / "gt_masks"        # mask anotasi manual (ground truth)
CALIB_FILE = ROOT / "data" / "calibration.txt"  # daftar file data kalibrasi (tidak ikut evaluasi)
OUT_DIR = ROOT / "outputs"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Parameter pengolahan citra (nilai awal, Tabel 3.4 di Bab III).
# CATATAN: nilai t_s dan t_v HARUS dikalibrasi ulang pada foto asli.
DEFAULTS = {
    "work_height": 1000,        # tinggi citra kerja (piksel), rasio aspek dipertahankan
    "blur_ksize": 7,            # kernel Gaussian blur (ganjil)
    "t_s": 55,                  # ambang saturasi: piksel S > t_s dianggap cairan berwarna
    "t_v": 120,                 # ambang value: piksel V < t_v dianggap gelap (boba)
    "bev_open_k": 7,            # opening elips untuk membersihkan kandidat area minuman
    "open_k": 3,                # opening elips untuk mask boba
    "close_k": 5,               # closing elips untuk mask boba
    "hole_max_area": 220,       # lubang (px) yang lebih kecil dari ini ditutup
    "min_contour_area": 80,     # kontur (px) yang lebih kecil dari ini dibuang
    "use_otsu": False,          # True = t_v dihitung otomatis dengan Otsu pada kanal V di dalam area minuman
}
