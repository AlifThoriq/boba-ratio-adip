# Boba Area Ratio (ADIP, Kelompok F3)

Estimasi rasio luas boba terhadap *Total Beverage Region Area* dari satu foto samping gelas bubble tea,
memakai pengolahan citra klasik (Python + OpenCV): Gaussian blur, BGR → HSV, mask area minuman (kanal S + convex hull),
threshold kanal V, morfologi, kontur, dan rasio.

> **Rasio = luas boba ÷ luas area minuman × 100.** Ini rasio luas proyeksi 2D, bukan volume 3D.

## 1. Instalasi (sekali saja)

```bash
cd boba-ratio-adip
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Coba langsung (pakai data demo)

Folder ini sudah berisi **12 gambar demo sintetis** (gambar buatan kode, bukan foto asli) beserta ground truth-nya.

```bash
python scripts/run_single.py data/raw/terkontrol_sedang_02.jpg   # satu gambar -> outputs/panels/
python scripts/run_batch.py                                       # semua gambar -> panel, mask, results.csv
python scripts/evaluate.py                                        # IoU, precision, recall, F1, MAE -> metrics.csv/txt, grafik
python scripts/tune_hsv.py data/raw/terkontrol_sedang_02.jpg      # kalibrasi dengan trackbar (butuh jendela GUI)
```

Hasil ada di folder `outputs/`: `panels/` (panel 4 kolom untuk Word dan PPT), `masks/`, `results.csv`,
`metrics.csv`, `metrics.txt`, `pred_vs_gt.png`.

## 3. Yang HARUS diganti untuk data asli

| # | Apa | Di mana | Cara |
|---|-----|---------|------|
| 1 | **Foto demo → foto asli** | `data/raw/` | Hapus semua `*.jpg` demo, taruh foto sendiri. Nama file: `<pencahayaan>_<jumlahboba>_<nomor>.jpg`, mis. `terkontrol_sedang_01.jpg` (pencahayaan: `terkontrol` / `bervariasi`; jumlah: `sedikit` / `sedang` / `banyak`). Pola nama ini dipakai `evaluate.py` untuk rekap per kondisi. |
| 2 | **Ground truth demo → anotasi manual sendiri** | `data/gt_masks/` | Hapus file demo. Untuk tiap foto **uji**, buat dua mask hitam-putih (putih = objek) dengan **ukuran sama dengan citra kerja (tinggi 1000 px)** atau ukuran foto asli (akan di-resize otomatis): `<nama>_boba.png` (hanya boba yang terlihat) dan `<nama>_beverage.png` (isi minuman di bawah permukaan, tanpa dinding gelas). Alat: GIMP (isi putih di layer baru lalu export PNG) atau LabelMe (export mask). |
| 3 | **Daftar data kalibrasi** | `data/calibration.txt` | Tulis 3–5 nama file (tanpa ekstensi) yang dipakai untuk menyetel parameter. File ini **tidak ikut dievaluasi**. Sisanya jadi data uji. |
| 4 | **Parameter T_S dan T_V** | `config.py` (`DEFAULTS`) | Nilai 55 dan 120 hanya cocok untuk gambar demo. Kalibrasi pada **data kalibrasi** dengan `scripts/tune_hsv.py` (tekan `s` untuk cetak nilai), lalu salin ke `config.py`. Setelah dikunci, jangan diubah lagi untuk data uji. |
| 5 | **Gambar untuk Word dan PPT** | `outputs/panels/*.png` | Ganti ilustrasi sintetis di PPT (Image Processing Pipeline) dengan panel dari foto asli. Hapus label "synthetic illustration" setelah diganti. |
| 6 | **Tabel 3.4 di Bab III** | Word | Isi ulang dengan parameter final dari `config.py`. |

Hal lain yang **tidak perlu** diganti: seluruh kode di `src/` dan `scripts/`.

## 4. Panduan foto agar pipeline bekerja

- Latar **polos dan terang** (kertas putih/krem). Latar gelap akan terbaca sebagai boba karena aturan `V < T_V`.
- Gelas dipotret **dari samping**, sejajar bagian tengah gelas, kamera di tripod, jarak tetap, tanpa flash dan zoom digital.
- Minuman **bening atau berwarna terang** (teh hijau, teh bening). *Milk tea* cokelat tua di luar batasan (kontras dengan boba hilang).
- Seluruh gelas harus masuk bingkai, gelas di tengah.
- Hindari pantulan lampu yang jenuh di dinding gelas. Boba yang tertutup pantulan akan terbaca sebagai bukan boba.

## 5. Struktur proyek

```
boba-ratio-adip/
├── README.md
├── requirements.txt
├── config.py                  # semua parameter (DEFAULTS), path
├── data/
│   ├── raw/                   # foto (GANTI dengan foto asli)
│   ├── gt_masks/              # <nama>_boba.png, <nama>_beverage.png (GANTI dengan anotasi sendiri)
│   └── calibration.txt        # nama file data kalibrasi
├── src/
│   ├── preprocess.py          # tahap 1-2: resize, Gaussian blur, BGR -> HSV
│   ├── segment_liquid.py      # tahap 3: Total Beverage Region Area (kanal S + convex hull)
│   ├── segment_boba.py        # tahap 4: threshold kanal V (opsional Otsu)
│   ├── morphology.py          # tahap 5: opening, closing, isi lubang
│   ├── measure.py             # tahap 6: kontur, luas, rasio
│   ├── visualize.py           # panel 4 kolom + overlay rasio
│   └── pipeline.py            # menyambung semua tahap
├── scripts/
│   ├── make_demo_data.py      # membuat data demo (tidak perlu dijalankan lagi)
│   ├── tune_hsv.py            # kalibrasi trackbar
│   ├── run_single.py          # satu gambar -> panel
│   ├── run_batch.py           # semua gambar -> results.csv
│   └── evaluate.py            # metrik terhadap ground truth
├── outputs/                   # hasil (panels, masks, results.csv, metrics.*)
└── report/                    # taruh Word, PPT, referensi
```

## 6. Catatan penting

- **Angka demo bukan hasil penelitian.** Gambar demo digambar dengan kode, jadi MAE, IoU, dan seterusnya di data demo hanya bukti bahwa kode berjalan. Jangan masukkan ke laporan sebagai hasil.
- Parameter default sama dengan Tabel 3.4 Bab III. Kalau berubah setelah kalibrasi, perbarui tabelnya.
- Pilihan Otsu: `python scripts/run_batch.py --otsu` (ambang V dihitung otomatis di dalam area minuman), berguna sebagai pembanding ambang manual.
- Boba yang menempel tidak dipisahkan (tanpa watershed) dan dihitung sebagai satu wilayah. Itu tidak memengaruhi rasio luas.
- Kalau dosen mewajibkan MATLAB, urutan tahapnya sama. Padanan fungsi: `imread`, `imgaussfilt`, `rgb2hsv` (H, S, V skala 0–1!), `imbinarize`, `imopen`, `imclose`, `imfill`, `bwboundaries`, `regionprops`.
