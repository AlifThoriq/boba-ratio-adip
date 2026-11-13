"""Tahap 4: threshold kanal V di dalam area minuman."""
import cv2
import numpy as np


def otsu_threshold_v(v_channel, bev_mask):
    """Ambang Otsu pada kanal V, hanya dari piksel di dalam area minuman."""
    vals = v_channel[bev_mask > 0].reshape(-1, 1)
    if vals.size == 0:
        return 0
    thr, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(thr)


def threshold_boba(hsv, bev_mask, t_v):
    v = hsv[:, :, 2]
    return (((v < t_v) & (bev_mask > 0)).astype(np.uint8)) * 255
