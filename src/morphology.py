"""Tahap 5: opening, closing, dan pengisian lubang kecil."""
import cv2
import numpy as np


def _ellipse(k):
    k = int(k)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def fill_small_holes(mask, max_area):
    inv = cv2.bitwise_not(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = mask.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < max_area:
            out[labels == i] = 255
    return out


def clean_mask(binary, open_k, close_k, hole_max_area):
    m = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _ellipse(open_k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(close_k))
    return fill_small_holes(m, hole_max_area)
