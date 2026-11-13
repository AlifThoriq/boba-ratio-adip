"""Tahap 1-2: baca citra, ubah ukuran, Gaussian blur, konversi BGR -> HSV."""
import cv2


def load_and_resize(path, work_height):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # OpenCV membaca sebagai BGR
    if img is None:
        raise FileNotFoundError(f"Tidak bisa membaca citra: {path}")
    h, w = img.shape[:2]
    scale = work_height / h
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * scale), work_height), interpolation=interp)


def blur_and_hsv(img_bgr, blur_ksize):
    k = int(blur_ksize) | 1  # pastikan ganjil
    blurred = cv2.GaussianBlur(img_bgr, (k, k), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)  # H: 0-179, S dan V: 0-255
    return blurred, hsv
