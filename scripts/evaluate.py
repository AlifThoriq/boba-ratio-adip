"""Bandingkan hasil otomatis dengan ground truth (anotasi manual).
Butuh: outputs/results.csv + outputs/masks (dari run_batch.py) dan data/gt_masks/<nama>_boba.png, <nama>_beverage.png.
File di data/calibration.txt TIDAK ikut dievaluasi (data kalibrasi)."""
import _path  # noqa
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import GT_DIR, OUT_DIR, CALIB_FILE


def read_mask(path, shape=None):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if shape is not None and m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def safe_div(a, b):
    return a / b if b else 0.0


results = pd.read_csv(OUT_DIR / "results.csv")
calib = set()
if CALIB_FILE.exists():
    calib = {l.strip() for l in CALIB_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")}
    calib = {c.rsplit(".", 1)[0] for c in calib}

rows = []
for _, r in results.iterrows():
    name = r["name"]
    if name in calib:
        continue
    pb = read_mask(OUT_DIR / "masks" / f"{name}_boba.png")
    gb = read_mask(GT_DIR / f"{name}_boba.png", pb.shape if pb is not None else None)
    gv = read_mask(GT_DIR / f"{name}_beverage.png", pb.shape if pb is not None else None)
    if pb is None or gb is None or gv is None:
        print(f"[lewati] {name}: mask ground truth belum ada di {GT_DIR}")
        continue
    tp = int((pb & gb).sum()); fp = int((pb & ~gb).sum()); fn = int((~pb & gb).sum())
    iou = safe_div(tp, tp + fp + fn)
    prec = safe_div(tp, tp + fp); rec = safe_div(tp, tp + fn)
    f1 = safe_div(2 * prec * rec, prec + rec)
    r_gt = 100.0 * safe_div(int(gb.sum()), int(gv.sum()))
    parts = name.split("_")
    rows.append({"name": name, "lighting": parts[0], "amount": parts[1] if len(parts) >= 3 else "-",
                 "R_gt_pct": round(r_gt, 2), "R_pred_pct": round(float(r["ratio_pct"]), 2),
                 "abs_error_pp": round(abs(r_gt - float(r["ratio_pct"])), 2),
                 "IoU": round(iou, 4), "Precision": round(prec, 4), "Recall": round(rec, 4), "F1": round(f1, 4)})

if not rows:
    raise SystemExit("Tidak ada gambar yang bisa dievaluasi (ground truth belum ada).")

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "metrics.csv", index=False)
num = ["abs_error_pp", "IoU", "Precision", "Recall", "F1"]
lines = [f"Jumlah citra uji : {len(df)}", f"MAE rasio        : {df['abs_error_pp'].mean():.2f} poin persen",
         f"IoU rata-rata    : {df['IoU'].mean():.4f}", f"Precision        : {df['Precision'].mean():.4f}",
         f"Recall           : {df['Recall'].mean():.4f}", f"F1-score         : {df['F1'].mean():.4f}",
         "", "Per kondisi pencahayaan:", df.groupby("lighting")[num].mean().round(3).to_string(),
         "", "Per jumlah boba:", df.groupby("amount")[num].mean().round(3).to_string()]
(OUT_DIR / "metrics.txt").write_text("\n".join(lines))
print("\n".join(lines))

fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=200)
lim = max(df["R_gt_pct"].max(), df["R_pred_pct"].max()) * 1.1 + 1
ax.plot([0, lim], [0, lim], "--", color="gray", lw=1)
ax.scatter(df["R_gt_pct"], df["R_pred_pct"], s=28, color="#244B43")
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("Rasio ground truth (%)"); ax.set_ylabel("Rasio hasil sistem (%)")
ax.set_title("Prediksi vs ground truth"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT_DIR / "pred_vs_gt.png")
print("\nTersimpan: metrics.csv, metrics.txt, pred_vs_gt.png di", OUT_DIR)
