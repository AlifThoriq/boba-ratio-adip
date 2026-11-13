"""Tahap 3: tentukan Total Beverage Region Area (penyebut rasio)."""
import cv2
import numpy as np


def beverage_mask(hsv, t_s, t_v, open_k):
    """Piksel S > t_s ATAU V < t_v -> kandidat; ambil kontur terbesar; isi convex hull."""
    _, s, v = cv2.split(hsv)
    cand = ((s > t_s) | (v < t_v)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_k), int(open_k)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(cand.shape, np.uint8)
    if not contours:
        return mask
    biggest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(biggest)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask
