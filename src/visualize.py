"""Panel 4 kolom: Citra asli -> Mask HSV -> Morfologi -> Kontur final + rasio."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
TEAL, AMBER = (190, 190, 0), (40, 150, 230)


def _crop_box(bev_mask, shape, margin=50):
    ys, xs = np.nonzero(bev_mask)
    if len(xs) == 0:
        return 0, 0, shape[1], shape[0]
    h, w = shape[:2]
    return (max(xs.min() - margin, 0), max(ys.min() - margin, 0),
            min(xs.max() + margin, w), min(ys.max() + margin, h))


def _titled(img, title, height=520):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = height / img.shape[0]
    img = cv2.resize(img, (max(int(img.shape[1] * s), 1), height))
    bar = np.full((46, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 31), FONT, 0.75, (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def final_overlay(img, bev_mask, contours, ratio):
    out = img.copy()
    cv2.drawContours(out, contours, -1, TEAL, 3, cv2.LINE_AA)
    x, y, w, h = cv2.boundingRect(bev_mask)
    cv2.rectangle(out, (x - 10, y - 10), (x + w + 10, y + h + 10), AMBER, 4, cv2.LINE_AA)
    label = f"Boba ratio: {ratio:.1f}%"
    (tw, th), _ = cv2.getTextSize(label, FONT, 1.2, 3)
    ty = max(y - 24, th + 14)
    cv2.rectangle(out, (x - 10, ty - th - 12), (x - 10 + tw + 20, ty + 10), (40, 30, 25), -1)
    cv2.putText(out, label, (x, ty), FONT, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    return out


def make_panel(res):
    x0, y0, x1, y1 = _crop_box(res["bev_mask"], res["img"].shape)
    c = lambda a: a[y0:y1, x0:x1]
    final = final_overlay(res["img"], res["bev_mask"], res["contours"], res["ratio_pct"])
    cols = [_titled(c(res["img"]), "1. Original"),
            _titled(c(res["binary"]), "2. HSV mask"),
            _titled(c(res["morph"]), "3. Morphology"),
            _titled(c(final), "4. Final contours")]
    sep = np.full((cols[0].shape[0], 10, 3), 255, np.uint8)
    parts = []
    for i, col in enumerate(cols):
        parts.append(col)
        if i < 3:
            parts.append(sep)
    return np.hstack(parts)
