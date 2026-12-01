# LabGuard PNL — Sistem Monitoring Kepatuhan Penggunaan Jas Laboratorium

Aplikasi berbasis *Computer Vision* dan Pengolahan Citra Digital untuk memantau kepatuhan penggunaan jas laboratorium ungu khas **Politeknik Negeri Lhokseumawe (PNL)** secara *real-time* melalui citra foto, webcam, maupun video CCTV POV.

## Fitur Utama
- **Two-Stage Person-First Detection (`two_stage_detector.py`)**:
  - **Tahap 1**: Mendeteksi subjek manusia (`yolov8n.pt`) dengan *per-person crop fallback* pada area padat.
  - **Tahap 2**: Mendeteksi jas lab (`runs/detect/train/weights/best.pt`) dan mengevaluasi korelasi anatomis torso kiri-kanan untuk membedakan pemakaian sah (**`Menggunakan Jas Lab`**) vs hanya dipegang, disangkutkan di bahu, atau tergeletak (**`Tidak Menggunakan Jas Lab`**).
- **Verifikasi Warna Ungu HSV (`color_verifier.py`)**: Kalibrasi spektrum HSV (`Hue 130–162`, `Sat 70–255`, `Val 40–240`, ambang kepadatan minimal `15%`) guna memfilter baju non-ungu.
- **Dashboard Web Monitoring (`app_web.py` + `templates/index.html`)**:
  - **Monitoring Citra**: Unggah foto atau uji sampel cepat dengan slider *confidence* dan *Multi-Scale TTA*.
  - **Video / CCTV POV**: Unggah rekaman video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) dengan *streaming* MJPEG beranotasi *real-time*.
  - **Live Kamera**: Streaming webcam langsung.
  - **Riwayat & Ekspor CSV**: Pencatatan otomatis ke SQLite (`labguard.db`) serta ekspor laporan CSV.
  - **Metrik & Log Training**: Kurva pelatihan, *confusion matrix*, dan tabel log 100 epoch dari `results.csv`.
- **Notebook Interaktif (`LabGuard_PNL_Notebook.ipynb`)**: Pipeline eksplorasi dataset, augmentasi, evaluasi, dan uji deteksi untuk demonstrasi praktikum.

## Ringkasan Evaluasi Model (`train_finetuned_v2` → `best.pt`)
Dilatih 100 epoch (terbaik di **Epoch 99**) menggunakan **1.392 citra** hasil duplikasi 24x & augmentasi dari 58 citra latih asli (`augment_and_finetune.py`), dengan data validasi (17 citra) dan pengujian (8 citra) tetap independen:

| Split Dataset | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **Validation (17 citra)** | 99.69% | 100.00% | 99.50% | 90.20% |
| **Testing (8 citra)** | 99.38% | 100.00% | 99.50% | 87.75% |

## Cara Menjalankan
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi web monitoring utama:
   ```bash
   python app_web.py
   ```
   Lalu buka `http://127.0.0.1:5000` di browser.

## Struktur File Utama
- `app_web.py` & `templates/index.html` — Server Flask & antarmuka dashboard monitoring web
- `two_stage_detector.py` — Mesin deteksi dua tahap (*Person-First* + verifikasi torso bilateral)
- `color_verifier.py` — Segmentasi ruang warna HSV ungu PNL
- `database.py` — Penyimpanan riwayat SQLite (`labguard.db`)
- `augment_and_finetune.py` — Generator augmentasi 24x & *fine-tuning* YOLOv8
- `LabGuard_PNL_Notebook.ipynb` — Notebook interaktif praktikum
- `predict_video.py`, `realtime_detect.py`, `evaluate_and_predict.py` — Skrip CLI untuk video, webcam, dan evaluasi
- `runs/detect/train/` — Bobot terlatih `best.pt`, grafik evaluasi, dan `results.csv`
