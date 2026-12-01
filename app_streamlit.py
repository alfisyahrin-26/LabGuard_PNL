"""
LabGuard PNL - Streamlit Dashboard (Sesuai PRD Section 9)
Sistem Monitoring Kepatuhan Penggunaan Jas Laboratorium
Politeknik Negeri Lhokseumawe (PNL)

Cara menjalankan:
  streamlit run app_streamlit.py

Atau sistem monitoring web utama (Flask):
  python app_web.py  --> buka di http://localhost:5000
"""

import os
import sys
import tempfile
from pathlib import Path
from datetime import datetime

# Matplotlib cache fix
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

# Streamlit config environment
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

import cv2
import numpy as np
import torch
import streamlit as st
import streamlit.runtime

# Panduan jika pengguna mengeksekusi dengan 'python app_streamlit.py'
if __name__ == "__main__" and not streamlit.runtime.exists():
    print("\n" + "=" * 65)
    print(" [PETUNJUK MENJALANKAN DASHBOARD STREAMLIT]")
    print(" File ini adalah dashboard interaktif berbasis Streamlit.")
    print(" Silakan jalankan melalui terminal dengan perintah:")
    print("    streamlit run app_streamlit.py")
    print("")
    print(" Atau jalankan sistem monitoring Web utama (Flask) yang direkomendasikan:")
    print("    python app_web.py  --> buka di http://localhost:5000")
    print("=" * 65 + "\n")
    sys.exit(0)

from two_stage_detector import TwoStageLabGuard
from database import init_db, log_detection, get_history, get_summary_stats, clear_history

# Setup Page Streamlit (Harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="LabGuard PNL - Monitoring Jas Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent

# Inisialisasi Database SQLite
init_db()

# Cache Model Two-Stage Detector
@st.cache_resource
def load_detector():
    return TwoStageLabGuard()

detector = load_detector()

# Header Antarmuka
st.title("🔬 LabGuard PNL")
st.subheader("Sistem Monitoring Kepatuhan Penggunaan Jas Laboratorium")
st.caption("Politeknik Negeri Lhokseumawe • Two-Stage Person & Lab-Coat Detection • Versi 1.1 (PRD Compliant)")

# Sidebar Kontrol (FR-09)
st.sidebar.header("⚙️ Pengaturan Parameter")
coat_conf = st.sidebar.slider("Ambang Confidence Jas Lab:", min_value=0.10, max_value=0.95, value=0.35, step=0.05)
person_conf = st.sidebar.slider("Ambang Confidence Person:", min_value=0.10, max_value=0.95, value=0.40, step=0.05)
use_tta = st.sidebar.checkbox("Mode Sensitif (TTA Multi-Scale)", value=True, help="Membantu mendeteksi jas lab pada pose duduk / terhalang meja")

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Sistem Web Utama (Flask):**\n\n"
    "Untuk streaming webcam video real-time FPS tinggi, jalankan:\n"
    "`python app_web.py`\n\n"
    "Lalu buka browser di `http://localhost:5000`."
)

# Summary Cards (PRD Section 8)
stats = get_summary_stats()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Pemeriksaan", stats["total_scans"])
col2.metric("Menggunakan Jas Lab", stats["detected_count"])
col3.metric("Tidak Menggunakan Jas Lab", stats["not_detected_count"])
col4.metric("Tingkat Kepatuhan K3", f"{stats['compliance_rate']}%")

st.divider()

# Navigasi Tab
tab1, tab2, tab3, tab4 = st.tabs([
    "📷 Monitoring Citra / Foto",
    "📹 Tangkapan Kamera Langsung",
    "📋 Riwayat Aktivitas Deteksi",
    "📈 Metrik Evaluasi Model"
])

# ==========================================
# TAB 1: MONITORING FOTO
# ==========================================
with tab1:
    st.subheader("Area Input Citra Pemantauan Laboratorium")
    uploaded_file = st.file_uploader("Unggah foto area laboratorium:", type=["jpg", "jpeg", "png"])
    
    st.write("Atau pilih sampel uji laboratorium:")
    c1, c2, c3 = st.columns(3)
    sample_path = None
    if c1.button("Sampel Lab 1 (Berdiri)"):
        sample_path = PROJECT_ROOT.parent / "jaslab" / "20261110_105505.jpg"
    if c2.button("Sampel Lab 2 (Berdiri)"):
        sample_path = PROJECT_ROOT.parent / "jaslab" / "20261110_105510.jpg"
    if c3.button("Sampel Lab 3 (Duduk / Meja)"):
        sample_path = PROJECT_ROOT / "debug_crop.jpg"

    target_image = None
    source_label = "Upload Foto"
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        target_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        source_label = "Upload Foto"
    elif sample_path and sample_path.exists():
        target_image = cv2.imread(str(sample_path))
        source_label = f"Sampel ({sample_path.name})"

    if target_image is not None:
        # Jalankan Two-Stage Detection
        annotated_img, overall_status, warning_msg, persons, coats, d_stats = detector.detect(
            target_image,
            person_conf=person_conf,
            coat_conf=coat_conf,
            use_tta=use_tta
        )

        res_col1, res_col2 = st.columns([3, 2])
        
        with res_col1:
            st.image(
                cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB),
                caption=f"Visualisasi Two-Stage Detection • Status: {overall_status}",
                width="stretch"
            )

        with res_col2:
            st.subheader("Hasil Analisis K3 Laboratorium")

            if overall_status == "Menggunakan Jas Lab":
                st.success(f"✅ **STATUS: {overall_status.upper()}**")
                st.write("Seluruh person di area lab terdeteksi mematuhi SOP K3 penggunaan jas laboratorium ungu PNL.")
            elif overall_status == "Area Pemantauan Kosong":
                st.info("ℹ️ **Area Pemantauan Kosong**: Tidak ada person terdeteksi.")
            else:
                st.error(f"⚠️ **STATUS: {overall_status.upper()}**")
                if warning_msg:
                    st.warning(f"🚨 **Peringatan K3:**\n{warning_msg}")

            # Metrik detail
            st.markdown("---")
            m_c1, m_c2 = st.columns(2)
            m_c1.metric("Jumlah Orang", d_stats["total_persons"])
            m_c2.metric("Memakai Jas Lab", d_stats["compliant_persons"])

            m_c3, m_c4 = st.columns(2)
            m_c3.metric("Pelanggaran K3", d_stats["violating_persons"])
            m_c4.metric("Hanya Dipegang", d_stats["holding_persons"])

            # Logging database
            avg_conf = np.mean([c["conf"] for c in coats]) if coats else 0.0
            avg_purple = np.mean([c["purple_pct"] for c in coats]) if coats else 0.0
            log_details = f"{d_stats['compliant_persons']}/{d_stats['total_persons']} person memakai jas lab"
            log_detection(overall_status, avg_conf, avg_purple, source_label, log_details)

# ==========================================
# TAB 2: LIVE CAMERA SNAPSHOT
# ==========================================
with tab2:
    st.subheader("📹 Pemantauan Kamera Langsung")
    st.info(
        "Ambil foto langsung melalui webcam untuk memverifikasi kepatuhan jas lab. "
        "Untuk pemantauan streaming video kontinu real-time (FPS tinggi), jalankan `python app_web.py`."
    )
    cam_input = st.camera_input("Ambil gambar via webcam:")
    
    if cam_input is not None:
        bytes_data = cam_input.getvalue()
        cv_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        
        annotated_cam, cam_status, cam_warning, cam_persons, cam_coats, cam_stats = detector.detect(
            cv_img,
            person_conf=person_conf,
            coat_conf=coat_conf,
            use_tta=use_tta
        )

        c_col1, c_col2 = st.columns([3, 2])
        with c_col1:
            st.image(
                cv2.cvtColor(annotated_cam, cv2.COLOR_BGR2RGB),
                caption=f"Hasil Tangkapan Kamera • {cam_status}",
                width="stretch"
            )

        with c_col2:
            st.subheader("Status Deteksi Kamera")
            if cam_status == "Menggunakan Jas Lab":
                st.success(f"✅ **STATUS: {cam_status.upper()}**")
            elif cam_status == "Area Pemantauan Kosong":
                st.info("ℹ️ Tidak ada orang di depan kamera.")
            else:
                st.error(f"⚠️ **STATUS: {cam_status.upper()}**")
                if cam_warning:
                    st.warning(f"🚨 {cam_warning}")

            avg_conf = np.mean([c["conf"] for c in cam_coats]) if cam_coats else 0.0
            avg_purple = np.mean([c["purple_pct"] for c in cam_coats]) if cam_coats else 0.0
            log_detection(cam_status, avg_conf, avg_purple, "Webcam", f"{cam_stats['compliant_persons']}/{cam_stats['total_persons']} orang patuh")

# ==========================================
# TAB 3: RIWAYAT DATABASE
# ==========================================
with tab3:
    st.subheader("📋 Riwayat Aktivitas Deteksi (Database SQLite)")
    history_data = get_history(limit=50)
    
    if history_data:
        try:
            import pandas as pd
            df = pd.DataFrame(history_data)
            st.dataframe(df)
            
            # Download CSV
            csv_bytes = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Unduh Laporan CSV",
                data=csv_bytes,
                file_name="riwayat_labguard_pnl.csv",
                mime="text/csv"
            )
        except Exception:
            st.write(history_data)

        if st.button("🗑 Bersihkan Riwayat Deteksi"):
            clear_history()
            st.success("Riwayat deteksi berhasil dibersihkan!")
            st.rerun()
    else:
        st.info("Belum ada riwayat deteksi yang tersimpan.")

# ==========================================
# TAB 4: METRIK EVALUASI
# ==========================================
with tab4:
    st.subheader("📈 Metrik Evaluasi Model YOLOv8 (Dataset Pengujian PNL)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision (P)", "99.38%")
    m2.metric("Recall (R)", "100.00%")
    m3.metric("mAP@50", "99.50%")
    m4.metric("mAP@50-95", "87.75%")
    
    c_img1, c_img2 = st.columns(2)
    with c_img1:
        res_plot = PROJECT_ROOT / "runs" / "detect" / "train" / "results.png"
        if res_plot.exists():
            st.image(str(res_plot), caption="Kurva Training & Validasi (Loss & mAP)", width="stretch")
    with c_img2:
        cm_plot = PROJECT_ROOT / "runs" / "detect" / "train" / "confusion_matrix.png"
        if cm_plot.exists():
            st.image(str(cm_plot), caption="Confusion Matrix Model", width="stretch")
