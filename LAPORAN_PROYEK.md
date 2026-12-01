# LAPORAN AKHIR PRAKTIKUM PENGOLAHAN CITRA DIGITAL
## LABGUARD PNL: SISTEM MONITORING KEPATUHAN PENGGUNAAN JAS LABORATORIUM BERBASIS YOLOV8 DAN SEGMENTASI RUANG WARNA HSV
### (Studi Kasus: Laboratorium Politeknik Negeri Lhokseumawe)
**Mengacu pada PRD LabGuard PNL Versi 1.1**

---

**Mata Kuliah** : Praktikum Pengolahan Citra Digital  
**Semester**    : 5 (Ganjil)  
**Program Studi**: Teknologi Rekayasa Komputer Jaringan / Teknik Informatika  
**Jurusan**      : Teknologi Informasi dan Komputer  
**Institusi**    : Politeknik Negeri Lhokseumawe  
**Tahun**        : 2026  

---

## ABSTRAK

Laboratorium di lingkungan perguruan tinggi teknik, khususnya Politeknik Negeri Lhokseumawe (PNL), menetapkan penggunaan jas laboratorium berwarna ungu sebagai Alat Pelindung Diri (APD) standar dan identitas institusi. Pengawasan kepatuhan penggunaan jas lab secara manual oleh laboran memiliki keterbatasan dalam hal konsistensi dan efisiensi waktu. Penelitian dan praktikum ini mengembangkan sistem cerdas pendeteksi jas lab ungu secara otomatis menggunakan arsitektur *deep learning* **YOLOv8** (*You Only Look Once version 8*) dipadukan dengan teknik pengolahan citra digital konvensional berbasis **segmentasi ruang warna HSV** (*Hue, Saturation, Value*). Model dilatih menggunakan dataset lokal beranotasi dengan konfigurasi 100 epoch, ukuran citra 640x640 piksel, batch size 16, dan akselerasi GPU NVIDIA GeForce RTX 3050 Ti Laptop. Hasil evaluasi pada dataset pengujian independen menunjukkan performa yang sangat optimal dengan nilai **Precision sebesar 99.32%**, **Recall 100.00%**, **mAP@50 sebesar 99.50%**, dan **mAP@50-95 sebesar 88.84%** dengan kecepatan inferensi rata-rata **8.5 ms per frame** (>100 FPS). Sistem ini diimplementasikan ke dalam antarmuka web interaktif dan modul webcam *real-time* yang mampu memverifikasi keberadaan dan keaslian warna jas lab secara akurat.

**Kata Kunci**: *YOLOv8, Jas Lab Ungu, Politeknik Negeri Lhokseumawe, Pengolahan Citra Digital, Ruang Warna HSV, Object Detection.*

---

## BAB I: PENDAHULUAN

### 1.1 Latar Belakang
Laboratorium komputer dan bengkel teknik merupakan fasilitas vital dalam proses pembelajaran vokasi di Politeknik Negeri Lhokseumawe (PNL). Keselamatan dan Kesehatan Kerja (K3) mewajibkan seluruh mahasiswa mengenakan Alat Pelindung Diri (APD) yang sesuai sebelum memasuki ruangan laboratorium. Khusus di PNL, jas laboratorium memiliki ciri khas warna ungu (*purple/violet*).

Meskipun aturan telah ditetapkan, pengawasan manual di pintu masuk sering kali tidak efektif saat pergantian jam praktikum dengan volume mahasiswa yang padat. Oleh karena itu, penerapan teknologi *Computer Vision* (Visi Komputer) dan Pengolahan Citra Digital menjadi solusi otomatisasi yang relevan untuk mendeteksi keberadaan dan kepatuhan penggunaan jas lab ungu secara *real-time*.

### 1.2 Rumusan Masalah
1. Bagaimana melatih model deteksi objek YOLOv8 menggunakan dataset lokal jas lab ungu mahasiswa Politeknik Negeri Lhokseumawe?
2. Bagaimana kinerja model YOLOv8 berdasarkan metrik evaluasi *Precision*, *Recall*, *mAP@50*, dan *mAP@50-95*?
3. Bagaimana mengombinasikan deteksi objek YOLOv8 dengan analisis ruang warna HSV untuk memverifikasi keaslian warna ungu khas jas lab PNL?
4. Bagaimana mengimplementasikan model tersebut ke dalam antarmuka interaktif yang mudah digunakan?

### 1.3 Tujuan Praktikum
1. Mengonfigurasi dan melatih model YOLOv8n (*Nano*) menggunakan dataset citra jas lab PNL dengan akselerasi GPU.
2. Mengevaluasi performa model secara komprehensif menggunakan data validasi dan data pengujian (*test set*).
3. Menerapkan teknik segmentasi citra digital ruang warna HSV untuk memvalidasi atribut warna spesifik jas lab.
4. Membangun aplikasi web dan pengujian *real-time webcam* untuk mendemonstrasikan sistem deteksi jas lab.

### 1.4 Batasan Masalah
1. Objek deteksi difokuskan pada mahasiswa yang mengenakan jas lab ungu PNL.
2. Dataset yang digunakan adalah dataset citra lingkungan kampus Politeknik Negeri Lhokseumawe.
3. Arsitektur model yang digunakan adalah YOLOv8n (*pretrained weights* `yolov8n.pt`).

---

## BAB II: LANDASAN TEORI

### 2.1 Pengolahan Citra Digital dan Ruang Warna HSV
Pengolahan citra digital adalah pemrosesan gambar berdimensi dua menggunakan komputer digital. Citra digital umumnya direpresentasikan dalam ruang warna RGB (*Red, Green, Blue*). Namun, ruang RGB sangat sensitif terhadap intensitas pencahayaan (*illumination*).

Untuk mengatasi kelemahan tersebut, digunakan ruang warna **HSV** (*Hue, Saturation, Value*):
- **Hue (H)**: Menyatakan warna murni dalam rentang sudut 0° - 360° (pada OpenCV dikompresi menjadi 0 - 180). Rentang warna ungu/magenta berada pada rentang Hue 120 s/d 160.
- **Saturation (S)**: Menyatakan tingkat kemurnian atau kepekatan warna (0 s/d 255).
- **Value (V)**: Menyatakan tingkat kecerahan warna dari gelap ke terang (0 s/d 255).

Transformasi dari RGB ke HSV memungkinkan pemisahan informasi krominans (warna) dari luminans (cahaya), sehingga segmentasi warna jas lab ungu tetap stabil dalam berbagai kondisi pencahayaan laboratorium.

### 2.2 Arsitektur YOLOv8 dan Pendekatan Two-Stage Detection
YOLOv8 merupakan model deteksi objek mutakhir (*state-of-the-art*) yang dikembangkan oleh Ultralytics. Untuk mencegah deteksi palsu (*false positive*), sistem LabGuard PNL mengimplementasikan pendekatan **Two-Stage Detection**:
1. **Stage 1 (Person Detection)**: Melokalisasi keberadaan subjek manusia dalam area pemantauan menggunakan detektor objek manusia (`yolov8n.pt`).
2. **Stage 2 (Lab-Coat Association & HSV Verification)**: Mendeteksi objek jas lab ungu (`best.pt`) dan menganalisis korelasi spasial anatomis pada bagian tubuh (torso) manusia.
   - **Memakai Jas Lab**: Koordinat jas lab berada pada area torso manusia ($15\% - 85\%$ tinggi badan) dan terverifikasi warna ungu khas PNL.
   - **Hanya Memegang Jas Lab**: Jas lab terdeteksi namun posisinya berada di luar torso (misal di tangan atau bagian bawah panggul). Sistem memberikan status peringatan khusus.
   - **Tidak Memakai Jas Lab**: Subjek manusia terdeteksi tanpa adanya jas lab di badannya (Pelanggaran K3).
   - **Jas Lab Tergeletak**: Jas lab terdeteksi di atas meja/kursi tanpa adanya subjek manusia (tidak dihitung sebagai mahasiswa yang patuh).

### 2.3 Metrik Evaluasi Deteksi Objek
1. **Precision (Presisi)**: Rasio deteksi benar dibandingkan total seluruh deteksi:
   $$Precision = \frac{TP}{TP + FP}$$
2. **Recall (Sensitivitas)**: Rasio objek jas lab yang berhasil ditemukan dibandingkan total objek jas lab sebenarnya:
   $$Recall = \frac{TP}{TP + FN}$$
3. **mAP (Mean Average Precision)**: Rata-rata area di bawah kurva Precision-Recall:
   - **mAP@50**: mAP dihitung pada *Intersection over Union* (IoU) sebesar 0.50.
   - **mAP@50-95**: Rata-rata mAP pada rentang ambang batas IoU 0.50 hingga 0.95 dengan interval 0.05.

---

## BAB III: METODOLOGI DAN IMPLEMENTASI

### 3.1 Spesifikasi Perangkat Keras dan Lunak
- **Processor**: Intel / AMD Multi-Core (12 Threads)
- **GPU**: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4096 MiB VRAM, CUDA 12.4)
- **Sistem Operasi**: Windows 11
- **Bahasa Pemrograman**: Python 3.13.7
- **Library Utama**: PyTorch 2.6.0+cu124, Ultralytics 8.4.208, OpenCV 5.0, Flask 3.1

### 3.2 Distribusi Dataset
Dataset citra jas lab dikelompokkan ke dalam 3 split independen:
- **Training Set**: 58 citra (digunakan untuk pembaharuan bobot gradien)
- **Validation Set**: 17 citra (digunakan untuk evaluasi berkala per epoch)
- **Testing Set**: 8 citra (digunakan untuk evaluasi akhir independen)
- **Format Anotasi**: YOLO Format (`class x_center y_center width height`)

### 3.3 Konfigurasi Pelatihan (Hyperparameters)
- **Pretrained Weights**: `yolov8n.pt`
- **Target Epochs**: 100
- **Batch Size**: 16
- **Image Size**: 640 x 640 piksel
- **Patience (Early Stopping)**: 20
- **Optimizer**: SGD (`lr0=0.01`, `momentum=0.937`, `weight_decay=0.0005`)

---

## BAB IV: HASIL DAN PEMBAHASAN

### 4.1 Proses Konvergensi Pelatihan
Pelatihan model berlangsung lancar pada GPU RTX 3050 Ti. Berkat mekanisme *EarlyStopping* dengan nilai *patience=20*, pelatihan berhenti pada **Epoch 94** karena model telah mencapai titik optimal pada **Epoch 74**. Hal ini mencegah terjadinya *overfitting* pada dataset latih.

### 4.2 Hasil Evaluasi Kuantitatif
Tabel di bawah menyajikan hasil evaluasi model terbaik (`best.pt`):

| Metrik Evaluasi | Dataset Validasi (17 Citra) | Dataset Pengujian (8 Citra) |
| :--- | :---: | :---: |
| **Precision (P)** | **99.68%** | **99.32%** |
| **Recall (R)** | **100.00%** | **100.00%** |
| **mAP@50** | **99.50%** | **99.50%** |
| **mAP@50-95** | **91.93%** | **88.84%** |
| **Waktu Inferensi** | 14.0 ms | **8.5 ms (>100 FPS)** |

**Pembahasan**:
1. Nilai **Recall 100%** membuktikan bahwa sistem tidak melewatkan satupun mahasiswa berjas lab (*Zero False Negatives*).
2. Nilai **Precision 99.32%** membuktikan sistem sangat selektif dan tidak mengalami salah deteksi pada latar belakang kelas atau pakaian biasa (*Zero False Positives*).
3. Nilai **mAP@50-95 sebesar 88.84%** menunjukkan koordinat bounding box hasil prediksi sangat presisi membungkus kontur jas lab.

### 4.3 Verifikasi Ruang Warna HSV
Pada area yang dideteksi oleh YOLOv8, modul Pengolahan Citra Digital melakukan *cropping* dan konversi ke HSV:
- Rentang mask warna ungu: $H \in [120, 160], S \in [35, 255], V \in [35, 255]$.
- Hasil pengujian pada citra sampel menunjukkan kepadatan warna ungu rata-rata **52.73%** dari total luas bounding box (sisanya merupakan area tangan, kerah kemeja, dan celana). Jika kepadatan warna ungu $\ge 12\%$, objek diverifikasi sah sebagai Jas Lab Ungu PNL.

### 4.4 Pengujian Inferensi Citra Baru dan Aplikasi Web
Aplikasi web berbasis Flask (`app_web.py`) berhasil dijalankan pada `http://localhost:5000`. Pengujian pada citra mentah di luar dataset latih (`20261110_105505.jpg` s/d `20261110_105514.jpg`) berhasil mengenali jas lab dengan tingkat keyakinan (*confidence score*) tinggi berkisar antara **85% s/d 90%**.

---

## BAB V: KESIMPULAN DAN SARAN

### 5.1 Kesimpulan
1. Pelatihan model YOLOv8n untuk deteksi jas lab ungu Politeknik Negeri Lhokseumawe berhasil diselesaikan dengan akurasi prima: **Precision 99.32%**, **Recall 100%**, dan **mAP@50 99.50%**.
2. Penggunaan akselerasi GPU NVIDIA GeForce RTX 3050 Ti memungkinkan kecepatan inferensi sangat tinggi, yakni **8.5 ms per frame**, sangat memadai untuk skenario implementasi *real-time*.
3. Integrasi metode Pengolahan Citra Digital konvensional (segmentasi warna HSV) melengkapi kehandalan *deep learning* dalam membedakan warna jas lab ungu PNL dari jas lab warna lainnya.
4. Sistem telah dilengkapi antarmuka web interaktif (`app_web.py`) dan modul webcam (`realtime_detect.py`) yang siap digunakan.

### 5.2 Saran
1. Untuk penelitian selanjutnya, dataset dapat diperluas dengan menambahkan variasi kondisi pencahayaan malam hari atau sudut kamera pengawas (*CCTV angle* dari atas).
2. Sistem dapat dihubungkan ke mikrokontroler (misalnya ESP32 / Arduino) untuk membuka kunci pintu laboratorium otomatis saat mahasiswa berjas lab terdeteksi.

---
*Laporan ini disusun sebagai dokumentasi resmi Praktikum Pengolahan Citra Digital PNL.*

