"""Membuat DATA DEMO sintetis (gelas + boba gambar) beserta ground truth-nya, supaya proyek bisa langsung dicoba.
Ini BUKAN data asli. Ganti dengan foto asli (lihat README)."""
import _path  # noqa
import cv2
import numpy as np
from config import RAW_DIR, GT_DIR, CALIB_FILE

W, H = 900, 1000
CX, TOP_Y, BOT_Y, TOP_HW, BOT_HW, LIQ_Y = 450, 120, 900, 270, 190, 230


def half_w(y):
    return BOT_HW + (TOP_HW - BOT_HW) * (BOT_Y - y) / (BOT_Y - TOP_Y)


def liquid_polygon():
    pts = []
    for y in (LIQ_Y, BOT_Y - 22):
        pts.append((CX - (half_w(y) - 10), y))
    for y in (BOT_Y - 22, LIQ_Y):
        pts.append((CX + (half_w(y) - 10), y))
    return np.array(pts, np.int32)


def make_cup(n_pearls, y_min, varied_light, seed):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (244, 240, 238), np.uint8)
    liq = np.zeros((H, W), np.uint8)
    cv2.fillPoly(liq, [liquid_polygon()], 255)
    g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    tea = (np.array((150, 208, 236), np.float32) * (1 - g) + np.array((105, 178, 222), np.float32) * g)
    tea = np.repeat(tea, W, axis=1).astype(np.uint8)
    img[liq > 0] = tea[liq > 0]

    gt = np.zeros((H, W), np.uint8)
    pearls, tries = [], 0
    while len(pearls) < n_pearls and tries < 30000:
        tries += 1
        r = int(rng.integers(22, 27))
        y = int(y_min + (BOT_Y - 22 - r - y_min) * rng.beta(2.2, 1.0))
        hw = half_w(y) - 10 - r - 2
        x = int(CX + rng.uniform(-hw, hw))
        if all((px - x) ** 2 + (py - y) ** 2 >= (0.93 * (pr + r)) ** 2 for px, py, pr in pearls):
            pearls.append((x, y, r))
    for x, y, r in pearls:
        cv2.circle(gt, (x, y), r, 255, -1, cv2.LINE_AA)
        b = int(rng.integers(0, 12))
        cv2.circle(img, (x, y), r, (24 + b, 34 + b, 58 + b), -1, cv2.LINE_AA)
        cv2.circle(img, (x - r // 3, y - r // 3), max(r // 6, 3), (78, 90, 122), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, (14, 20, 36), 2, cv2.LINE_AA)

    for sign in (-1, 1):
        cv2.line(img, (int(CX + sign * half_w(TOP_Y)), TOP_Y), (int(CX + sign * half_w(BOT_Y)), BOT_Y), (196, 200, 204), 6, cv2.LINE_AA)
    cv2.line(img, (int(CX - half_w(TOP_Y)) - 8, TOP_Y), (int(CX + half_w(TOP_Y)) + 8, TOP_Y), (176, 180, 186), 7, cv2.LINE_AA)
    cv2.line(img, (int(CX - half_w(BOT_Y)), BOT_Y), (int(CX + half_w(BOT_Y)), BOT_Y), (196, 200, 204), 8, cv2.LINE_AA)

    def streak(x_top, x_bot, width, alpha):
        pts = np.array([(CX - half_w(150) + x_top, 150), (CX - half_w(150) + x_top + width, 150),
                        (CX - half_w(870) + x_bot + width, 870), (CX - half_w(870) + x_bot, 870)], np.int32)
        m = np.zeros((H, W), np.float32)
        cv2.fillPoly(m, [pts], 1.0)
        return cv2.GaussianBlur(m, (0, 0), 3) * alpha

    for m in (streak(34, 30, 18, 0.50 if varied_light else 0.24), streak(2 * int(half_w(150)) - 60, 2 * int(half_w(870)) - 56, 8, 0.2)):
        img = (img * (1 - m[..., None]) + 255 * m[..., None]).astype(np.uint8)
    if varied_light:  # cahaya tidak merata: gradien kiri-kanan
        grad = np.linspace(0.82, 1.06, W, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 2.6, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 0.7), gt, liq


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True); GT_DIR.mkdir(parents=True, exist_ok=True)
    levels = {"sedikit": (14, 700), "sedang": (28, 620), "banyak": (44, 540)}
    names = []
    seed = 100
    for light in ("terkontrol", "bervariasi"):
        for lvl, (n, ymin) in levels.items():
            for k in (1, 2):
                seed += 1
                img, gt, liq = make_cup(n, ymin, light == "bervariasi", seed)
                name = f"{light}_{lvl}_{k:02d}"
                cv2.imwrite(str(RAW_DIR / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(GT_DIR / f"{name}_boba.png"), gt)
                cv2.imwrite(str(GT_DIR / f"{name}_beverage.png"), liq)
                names.append(name)
    calib = ["terkontrol_sedikit_01", "terkontrol_sedang_01", "bervariasi_banyak_01"]
    CALIB_FILE.write_text("# Daftar data kalibrasi (satu nama file per baris, tanpa ekstensi). File ini TIDAK ikut evaluasi.\n" + "\n".join(calib) + "\n")
    print(f"{len(names)} gambar demo + ground truth dibuat di {RAW_DIR} dan {GT_DIR}")


if __name__ == "__main__":
    main()
