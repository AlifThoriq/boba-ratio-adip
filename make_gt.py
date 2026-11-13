import os
import glob
import cv2
import numpy as np

# Direktori proyek
RAW_DIR = "data/raw"
GT_DIR = "data/gt_masks"

os.makedirs(GT_DIR, exist_ok=True)

# Ambil semua file gambar di data/raw
image_paths = glob.glob(os.path.join(RAW_DIR, "*.jpg")) + glob.glob(os.path.join(RAW_DIR, "*.png"))

if not image_paths:
    print("Tidak ada gambar ditemukan di data/raw/")
    exit()

print(f"Ditemukan {len(image_paths)} gambar. Membuat mask ground truth otomatis...")

for img_path in image_paths:
    filename = os.path.splitext(os.path.basename(img_path))[0]
    img = cv2.imread(img_path)
    if img is None:
        continue
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    
    # 1. Buat Mask Beverage (Area Minuman)
    # Asumsi latar belakang putih (> 230), area minuman adalah yang di dalam gelas
    _, thresh_bg = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY_INV)
    
    # Morfologi untuk merapikan area minuman
    kernel = np.ones((5,5), np.uint8)
    bev_mask = cv2.morphologyEx(thresh_bg, cv2.MORPH_CLOSE, kernel, iterations=3)
    bev_mask = cv2.morphologyEx(bev_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Ambil kontur terbesar sebagai area gelas/minuman
    contours, _ = cv2.findContours(bev_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_bev = np.zeros((h, w), dtype=np.uint8)
    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        cv2.drawContours(final_bev, [largest_cnt], -1, 255, -1)
        # Isi lubang di dalam kontur
        final_bev = cv2.bitwise_not(cv2.bitwise_not(final_bev))
        
    # 2. Buat Mask Boba (Area gelap di dalam area minuman)
    # Boba adalah bagian yang sangat gelap (misal V < 80 atau Gray < 80) di dalam area minuman
    _, boba_thresh = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)
    
    # Batasi hanya di dalam area beverage
    final_boba = cv2.bitwise_and(boba_thresh, boba_thresh, mask=final_bev)
    
    # Bersihkan noise kecil untuk boba
    boba_kernel = np.ones((3,3), np.uint8)
    final_boba = cv2.morphologyEx(final_boba, cv2.MORPH_OPEN, boba_kernel, iterations=1)
    
    # Simpan hasil ke data/gt_masks/
    bev_out_path = os.path.join(GT_DIR, f"{filename}_beverage.png")
    boba_out_path = os.path.join(GT_DIR, f"{filename}_boba.png")
    
    cv2.imwrite(bev_out_path, final_bev)
    cv2.imwrite(boba_out_path, final_boba)
    print(f"Berhasil membuat: {filename}_beverage.png & {filename}_boba.png")

print("Semua mask ground truth selesai dibuat secara otomatis!")