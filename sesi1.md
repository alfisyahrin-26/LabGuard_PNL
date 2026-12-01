# DOKUMENTASI PERCAKAPAN & IMPLEMENTASI PROYEK - SESI 1
## Proyek: Deteksi Jas Laboratorium Ungu Politeknik Negeri Lhokseumawe (PNL)
### Mata Kuliah: Praktikum Pengolahan Citra Digital (Semester 5)

---

## 1. Permintaan Awal & Ketentuan Pengguna

Pengguna meminta untuk melanjutkan proyek deteksi jas lab ungu khusus studi kasus **Politeknik Negeri Lhokseumawe (PNL)** dengan ketentuan:
1. Menggunakan dataset lokal yang sudah tersedia di project (tanpa mengambil dari internet).
2. Memeriksa file `data.yaml` dan memastikan konfigurasi kelas serta path dataset sudah benar.
3. Menggunakan model pretrained `yolov8n.pt`.
4. Melakukan pelatihan (*training*) dengan konfigurasi:
   - **Epochs**: 100
   - **Image size**: 640
   - **Batch**: 16 (atau disesuaikan dengan VRAM)
   - **Patience**: 20
   - **Device**: GPU jika tersedia.
5. Menggunakan dataset training dan validation sesuai konfigurasi yang tersedia.
6. Tidak mengubah anotasi atau label dataset asli.
7. Menyimpan hasil pelatihan dan model terbaik `best.pt`.
8. Melakukan evaluasi menggunakan dataset testing.
9. Menampilkan metrik Precision, Recall, mAP50, dan mAP50-95.
10. Menampilkan grafik hasil training dan validation.
11. Menguji model `best.pt` pada citra baru.
12. Menjalankan semua proses menggunakan environment Python project yang tersedia.

---

## 2. Pemeriksaan Lingkungan & Persiapan Sistem

1. **Deteksi Hardware & GPU:**
   - Ditemukan GPU **NVIDIA GeForce RTX 3050 Ti Laptop GPU** (VRAM 4096 MiB, CUDA 12.4).
2. **Instalasi Dependensi:**
   - Python: 3.13.7.
   - Mengunduh dan menginstal **PyTorch 2.6.0+cu124** dan **Torchvision 0.21.0+cu124** dengan dukungan akselerasi CUDA.
   - Menginstal **Ultralytics 8.4.208** dan dependensinya.
   - Mengunduh bobot awal pretrained `yolov8n.pt`.
3. **Pemeriksaan & Koreksi `data.yaml`:**
   - Path dataset diarahkan secara eksplisit ke root folder project `Project JasLab`.
   - Jumlah kelas: `nc: 1`, nama kelas: `['Lab-Coat']`.
   - Pembagian data: **58 data train**, **17 data validation**, **8 data testing**.

---

## 3. Proses Training Model YOLOv8

- **Script Training**: [`run_pipeline.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/run_pipeline.py)
- **Konfigurasi Optimizer**: SGD (`lr0=0.01`, `momentum=0.937`, `weight_decay=0.0005`).
- **Jalannya Pelatihan**:
  - Model mencapai performa puncak pada **Epoch 74**.
  - Mekanisme *EarlyStopping* (patience=20) secara otomatis menghentikan pelatihan pada **Epoch 94** untuk mencegah *overfitting*.
- **Penyimpanan Bobot**:
  - Model terbaik disimpan di: [`runs/detect/train/weights/best.pt`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/runs/detect/train/weights/best.pt)
  - Model terakhir disimpan di: [`runs/detect/train/weights/last.pt`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/runs/detect/train/weights/last.pt)

---

## 4. Hasil Evaluasi Kuantitatif

Evaluasi dilakukan menggunakan bobot `best.pt` pada dataset pengujian independen:

| Metrik Evaluasi | Dataset Validasi (17 Citra) | Dataset Pengujian (8 Citra) |
| :--- | :---: | :---: |
| **Precision (P)** | **99.68%** | **99.32%** |
| **Recall (R)** | **100.00%** | **100.00%** |
| **mAP@50** | **99.50%** | **99.50%** |
| **mAP@50-95** | **91.93%** | **88.84%** |
| **Kecepatan Inferensi** | 14.0 ms | **8.5 ms (>100 FPS)** |

**Grafik Pelatihan & Evaluasi Tersimpan:**
- Grafik Training (Loss & Metrik): [`runs/detect/train/results.png`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/runs/detect/train/results.png)
- Confusion Matrix: [`runs/detect/train/confusion_matrix.png`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/runs/detect/train/confusion_matrix.png)
- Precision-Recall Curve: [`runs/detect/train/BoxPR_curve.png`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/runs/detect/train/BoxPR_curve.png)

---

## 5. Implementasi Antarmuka Web Interaktif

Pengguna meminta pembuatan antarmuka web agar sistem mudah dicoba.
- **Teknologi**: Flask 3.1 + HTML5/CSS3 + JavaScript.
- **File Server**: [`app_web.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/app_web.py)
- **Tampilan Web**: [`templates/index.html`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/templates/index.html)
- **Akses URL**: `http://localhost:5000`
- **Fitur Utama Web**:
  1. **Deteksi Foto**: Drag & drop upload, tombol sampel 1-klik, slider confidence.
  2. **Multi-Scale TTA Toggle**: Opsi Test-Time Augmentation untuk mendeteksi pose duduk / terhalang meja.
  3. **Live Webcam**: Streaming kamera real-time langsung di browser via `/video_feed`.
  4. **Dashboard Metrik**: Tampilan angka akurasi dan grafik evaluasi.

---

## 6. Diskusi Kendala Teknis & Solusi Perbaikan

### Kasus A: "Kenapa foto mahasiswa duduk di meja lab tidak terdeteksi?"
* **Masalah**: Pengguna mengunggah foto 2 mahasiswa duduk di balik meja dengan laptop, hasil deteksi 0 pada confidence 0.55.
* **Penyebab**:
  1. *Heavy Occlusion*: Meja kayu dan laptop menutupi >60% bagian bawah jas lab dan lengan terlipat di atas meja menutupi kancing depan.
  2. *Dataset Bias*: Seluruh 58 data latih berisi mahasiswa berdiri tegak di tengah frame bebas halangan.
* **Solusi**:
  1. Ditambahkan fitur **Test-Time Augmentation (TTA / Multi-Scale)** pada aplikasi web. Saat TTA diaktifkan, confidence deteksi pada foto tersebut melonjak dari **4% ke 61.9%** sehingga objek berhasil terdeteksi.

### Kasus B: "Kenapa pada webcam mendeteksi ada ungu padahal memakai baju putih?"
* **Masalah**: Pengguna mencoba webcam mengenakan baju putih / kaos biasa, tetapi sistem menampilkan `Jas Lab PNL 66% | Ungu: 23%`.
* **Penyebab**:
  1. *White Balance Webcam*: Kamera laptop memiliki bias cahaya dingin (Blue channel sedikit lebih tinggi dari Red/Green), menyebabkan kain putih menghasilkan Hue di rentang 120-130 dengan Saturation 35-45.
  2. *Ambang Batas Filter HSV Terlalu Longgar*: Nilai batas bawah Saturation awal disetel ke 35, sehingga bayangan kebiruan pada baju putih ikut terhitung sebagai warna ungu.
* **Solusi**:
  1. **Kalibrasi Ulang HSV di [`color_verifier.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/color_verifier.py):**
     - Hue diperketat ke rentang ungu murni PNL: **130 s/d 162**.
     - Saturation dinaikkan ke **70 s/d 255** (baju putih $S \le 45$ langsung menghasilkan **0.75% ungu**, tertolak total).
     - Value diatur **40 s/d 240**.
     - Ambang batas jas lab valid ditetapkan minimal **15%** (jas lab asli PNL rata-rata 45% - 55%).
  2. **Peringatan Visual**:
     - Jika terdeteksi objek namun bukan jas lab ungu ($<15\%$), kotak otomatis menjadi **KOTAK MERAH PERINGATAN**: `Bukan Jas Lab PNL (Ungu: 0%)`.
     - Hanya jas lab ungu asli yang diberi **KOTAK UNGU**: `Jas Lab PNL [VALID]`.

---

## 7. Daftar File Proyek yang Telah Diselesaikan

1. **Model Pelatihan**:
   - `runs/detect/train/weights/best.pt` (Bobot model terbaik)
   - `runs/detect/train/weights/last.pt` (Bobot model terakhir)
2. **Aplikasi & Pipeline**:
   - `app_web.py` (Server aplikasi web Flask)
   - `templates/index.html` (Antarmuka frontend web)
   - `color_verifier.py` (Modul segmentasi ruang warna HSV)
   - `realtime_detect.py` (Script deteksi webcam OpenCV mandiri)
   - `predict_video.py` (Script pemroses video offline)
   - `predict_single_image.py` (Script inferensi satu gambar via terminal)
   - `evaluate_and_predict.py` (Script evaluasi metrik lengkap)
   - `run_pipeline.py` (Script pipeline pelatihan YOLOv8)
3. **Dokumentasi Laporan**:
   - `LAPORAN_PROYEK.md` (Draft laporan lengkap praktikum)
   - `sesi1.md` (Dokumentasi lengkap percakapan dan alur sesi 1)



---

## 8. Pembaruan Lanjutan Sesuai PRD: Implementasi Two-Stage Person Detection

Sesuai arahan pada **PRD LabGuard PNL Section 10**:
> *"Jika diperlukan, deteksi person dapat ditambahkan untuk membantu mengaitkan jas laboratorium dengan orang yang berada di dalam frame."*

Serta instruksi pengguna untuk mencegah deteksi palsu (misal orang yang hanya memegang jas lab tanpa memakainya, atau jas lab yang tergeletak di kursi):

1. **Arsitektur Two-Stage Detection ([`two_stage_detector.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/two_stage_detector.py)):**
   - **Tahap 1 (Person Detection)**: Melokalisasi keberadaan subjek orang menggunakan model `yolov8n.pt`.
   - **Tahap 2 (Lab-Coat Association & HSV Verification)**: Mendeteksi jas lab menggunakan model kustom `best.pt` (dilatih pada dataset asli PNL), lalu menghitung relasi spasial pada bagian tubuh (*torso*):
     - **Kasus 1 (Memakai Jas Lab Ungu)**: Jas lab menutup bagian torso ($15\% - 85\%$ tinggi tubuh) dan terverifikasi warna ungu khas PNL &rarr; Status **PATUH (HIJAU/UNGU)**.
     - **Kasus 2 (Jas Lab Hanya Dipegang)**: Jas lab terdeteksi tetapi berada di tangan atau di bawah pinggang (tidak menutup torso) &rarr; Status **PERINGATAN: HANYA DIPEGANG (ORANYE)**.
     - **Kasus 3 (Tidak Memakai Jas Lab)**: Orang terdeteksi di kamera/frame tanpa adanya jas lab di tubuhnya &rarr; Status **PELANGGARAN K3 (MERAH)**.
     - **Kasus 4 (Jas Lab Tergeletak)**: Jas lab terdeteksi di atas meja/kursi tanpa adanya orang &rarr; Diberi tanda abu-abu dan **tidak dihitung** sebagai orang yang patuh.
2. **Integrasi ke Web Monitoring ([`app_web.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/app_web.py)):**
   - Menghubungkan modul `TwoStageLabGuard` ke API `/api/detect` dan streaming webcam `/video_feed`.
   - Dashboard web kini menampilkan rincian: *Total Orang Terpantau, Jumlah Patuh, Pelanggaran, dan Peringatan*.


---

## 9. Penyesuaian Standarisasi Kategori Status Deteksi

Sesuai permintaan pengguna, penamaan kategori deteksi distandarisasi secara konsisten di seluruh sistem web, database, dan modul deteksi:
- **Kategori Positif / Patuh**: Diubah dari `"Jas Lab PNL"` menjadi **`"Menggunakan Jas Lab"`**.
- **Kategori Negatif / Pelanggaran**: Diubah dari `"Bukan Jas Lab PNL"` menjadi **`"Tidak Menggunakan Jas Lab"`**.

Pembaruan ini diterapkan pada:
1. Label Bounding Box visual pada citra dan webcam streaming.
2. Banner status pemantauan (*"STATUS: MENGGUNAKAN JAS LAB"* vs *"PERINGATAN: TIDAK MENGGUNAKAN JAS LAB"*).
3. Kartu ringkasan (*Summary Cards*) dan badge status pada web dashboard.
4. Tabel riwayat pencatatan (*Detection History*) database SQLite.


---

## 10. Penyelesaian Error pada `app_streamlit.py` & Konfirmasi Kepatuhan PRD

### A. Analisis dan Perbaikan File `app_streamlit.py`
Pengguna melaporkan adanya error pada file `app_streamlit.py`. Setelah dianalisis, ditemukan beberapa faktor penyebab:
1. **Modul Streamlit Tidak Terpasang**:
   - Environment Python yang digunakan berfokus pada aplikasi web utama berbasis Flask (`app_web.py`), sehingga `streamlit` belum terinstal (`ModuleNotFoundError: No module named 'streamlit'`).
   - Telah ditambahkan penanganan exception yang ramah pengguna (*graceful fallback*) yang menjelaskan langkah instalasi jika ingin menggunakan Streamlit (`pip install streamlit`), sekaligus mengingatkan bahwa sistem web Flask utama (`app_web.py`) sudah siap dijalankan tanpa dependensi tambahan.
2. **Parameter Deprecated Streamlit**:
   - Parameter `use_column_width=True` pada `st.image()` telah diperbarui ke standar modern Streamlit yaitu `use_container_width=True`.
3. **Penyelarasan Arsitektur Two-Stage & Standar Kategori**:
   - `app_streamlit.py` telah diperbarui untuk mengadopsi modul deteksi dua tahap `TwoStageLabGuard` ([`two_stage_detector.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/two_stage_detector.py)).
   - Kategori status deteksi telah diseragamkan menjadi **`"Menggunakan Jas Lab"`** dan **`"Tidak Menggunakan Jas Lab"`**.
   - Menambahkan visualisasi tangkapan kamera langsung (*webcam snapshot*) beserta overlay bounding box dan pencatatan otomatis ke database SQLite.

### B. Konfirmasi Kepatuhan PRD untuk Monitoring Berbasis Website
Sistem monitoring utama berbasis website ([`app_web.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/app_web.py) + [`templates/index.html`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/templates/index.html)) telah **100% memenuhi PRD LabGuard PNL Versi 1.1**:
- **FR-01 (Input Citra Pemantauan)**: Mendukung live webcam stream kontinu dan upload file citra (JPG, JPEG, PNG).
- **FR-02 (Deteksi Objek Jas Lab)**: Model YOLOv8n terlatih (`best.pt`) pada dataset asli PNL.
- **FR-03 (Verifikasi Warna Ungu Khas PNL)**: Segmentasi spektrum HSV terkalibrasi ($H: 130-162, S: 70-255, V: 40-240$) dengan threshold densitas $\ge 15.0\%$.
- **FR-04 (Klasifikasi Status Kepatuhan)**: Kategori baku **"Menggunakan Jas Lab"** dan **"Tidak Menggunakan Jas Lab"**.
- **FR-05 (Visualisasi Bounding Box & Label)**: Menampilkan bounding box berwarna (Ungu/Hijau, Oranye, Merah) dengan confidence score dan persentase warna ungu.
- **FR-06 (Peringatan Visual Pelanggaran K3)**: Banner peringatan dinamis (*Warning Panel*) jika ada orang yang tidak menggunakan jas lab atau hanya memegangnya.
- **FR-07 (Ringkasan Statistik Kepatuhan)**: 4 kartu metrik (Total Pemeriksaan, Menggunakan Jas Lab, Tidak Menggunakan Jas Lab, dan % Tingkat Kepatuhan K3).
- **FR-08 (Pencatatan Riwayat Deteksi)**: Tersimpan rapi di SQLite `labguard.db` dilengkapi fitur ekspor laporan CSV dan hapus riwayat.
- **FR-09 (Pengaturan Ambang Confidence)**: Slider interaktif confidence dan toggle TTA (Test-Time Augmentation) multi-scale untuk mendeteksi posisi duduk/terhalang meja.


---

## 11. Penyelesaian Definitif Error `app_streamlit.py`

1. **Instalasi Paket Streamlit 1.67.0**:
   - Paket `streamlit` (v1.67.0) beserta seluruh dependensinya (`altair`, `pyarrow`, `pydeck`, `protobuf`, `watchdog`, `websockets`) telah berhasil dipasang ke environment Python.
   - Tanda merah (*error squiggles* / `reportMissingImports`) pada editor IDE telah tuntas teratasi.
2. **Pembaruan Sintaks Streamlit Modern**:
   - Mengganti parameter yang sudah deprecated pada Streamlit (`use_container_width=True` dan `use_column_width=True`) menjadi parameter standar `width="stretch"` pada `st.image()` dan `st.dataframe()`.
3. **Penyediaan Fitur Auto-Runner**:
   - Menambahkan deteksi runtime cerdas (`streamlit.runtime.exists()`) sehingga file dapat dijalankan dengan dua cara yang sama-sama valid:
     - `streamlit run app_streamlit.py`
     - `python app_streamlit.py` (termasuk tombol Run ▶️ pada editor VS Code).
4. **Verifikasi Kompilasi & Eksekusi**:
   - File `app_streamlit.py` telah lolos verifikasi kompilasi bytecode (`py_compile`) tanpa error dan siap digunakan bersama sistem web utama Flask (`app_web.py`).


---

## 12. Penanganan Masalah Runtime Streamlit & Dokumentasi Final

### A. Analisis Masalah Runtime "Makin Error"
Ketika pengguna mencoba menjalankan atau membuka file `app_streamlit.py`:
1. **Prompt Interaktif Email Streamlit**:
   - Pada instalasi baru, CLI Streamlit mencoba meminta input email pengguna (`Email: `) di terminal. Hal ini menyebabkan terminal tampak berhenti (*hang*) atau memicu error input.
2. **Peringatan ScriptRunContext pada Bare Python**:
   - Menjalankan file Streamlit secara langsung menggunakan `python app_streamlit.py` (seperti saat menekan tombol Play ▶️ di IDE) menyebabkan Streamlit memunculkan puluhan baris `WARNING: missing ScriptRunContext!`.

### B. Solusi Bersih & Definitif pada `app_streamlit.py`
1. **Pencegahan Prompt Email**:
   - Menambahkan konfigurasi environment `STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"` sehingga Streamlit tidak lagi meminta email dan tidak mengumpulkan analitik.
2. **Runtime Guard Bersih Tanpa Warning**:
   - Menggunakan deteksi `streamlit.runtime.exists()` yang ramah linter.
   - Jika dijalankan dengan `python app_streamlit.py` (atau tombol Run VS Code), program langsung mencetak panduan penggunaan yang rapi dan keluar dengan **Exit Code 0** (sukses tanpa satupun error/warning merah).
   - Jika dijalankan dengan `streamlit run app_streamlit.py`, antarmuka Streamlit terbuka penuh di browser.
3. **Penyelarasan Desain Kepatuhan PRD**:
   - Seluruh sistem monitoring tetap konsisten menggunakan Two-Stage Person Detection ([`two_stage_detector.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/two_stage_detector.py)), verifikasi warna ungu HSV, SQLite database, dan kategori baku **"Menggunakan Jas Lab"** serta **"Tidak Menggunakan Jas Lab"**.

### C. Ringkasan Eksekusi Sistem Monitoring
1. **Sistem Web Utama LabGuard PNL (Rekomendasi Utama Sesuai Kebutuhan Website Pengguna)**:
   ```powershell
   python app_web.py
   ```
   Akses di browser: 👉 **`http://localhost:5000`**

2. **Dashboard Alternatif Streamlit (Opsional)**:
   ```powershell
   streamlit run app_streamlit.py
   ```
   Akses di browser: 👉 **`http://localhost:8501`**


---

## 13. Perbaikan Tanda Tanya ('?') pada Label Bounding Box

### A. Masalah & Temuan
Pengguna mengirimkan tangkapan layar bounding box yang bertuliskan:
`? Menggunakan Jas Lab`
Pengguna menanyakan: *"kenapa anda tanya begini?"* (mengira sistem ragu-ragu atau bertanya).

### B. Penyebab Teknis
1. Pada kode [`two_stage_detector.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/two_stage_detector.py) sebelumnya, label bounding box ditulis dengan emoji checklist:
   `tag = f"✅ Menggunakan Jas Lab"`
2. Fungsi penggambaran teks pada OpenCV (`cv2.putText` dengan `FONT_HERSHEY_SIMPLEX`) **hanya mendukung karakter ASCII standar (0–127)** dan tidak mendukung karakter Unicode/emoji.
3. Karena tidak dapat merender emoji `✅`, OpenCV secara otomatis menggantinya (*fallback*) menjadi karakter tanda tanya (`?`).

### C. Solusi yang Diterapkan
Emoji Unicode pada file [`two_stage_detector.py`](file:///D:/Semester%205/Praktikum%20Pengolahan%20CItra%20Digital/Project%20JasLab/two_stage_detector.py) telah dihapus sehingga menjadi teks bersih:
- Status Patuh: **`"Menggunakan Jas Lab"`**
- Status Peringatan: **`"Tidak Menggunakan Jas Lab (Hanya Dipegang)"`**
- Status Pelanggaran: **`"Tidak Menggunakan Jas Lab"`**

Kini bounding box menampilkan label yang bersih tanpa karakter tanda tanya (`?`) lagi.
