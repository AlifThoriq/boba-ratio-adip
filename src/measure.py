"""Tahap 6: kontur, luas, dan rasio."""
import cv2
import numpy as np


def final_boba_mask(morph, min_area):
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = [c for c in contours if cv2.contourArea(c) >= min_area]
    mask = np.zeros(morph.shape, np.uint8)
    cv2.drawContours(mask, keep, -1, 255, thickness=-1)
    return mask, keep


def area_ratio(boba_mask, bev_mask):
    a_boba = int(cv2.countNonZero(boba_mask))
    a_bev = int(cv2.countNonZero(bev_mask))
    ratio = 100.0 * a_boba / a_bev if a_bev else 0.0
    return a_boba, a_bev, ratio
