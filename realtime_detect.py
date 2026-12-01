"""
LabGuard PNL - Real-time Webcam Monitoring Script
Sesuai PRD Section 6, 7, 8:
- Menampilkan bounding box pada jas lab yang terdeteksi (FR-03)
- Menampilkan status 'Jas Lab Terdeteksi' atau 'Jas Lab Tidak Terdeteksi' (FR-05)
- Menampilkan peringatan visual ketika tidak terdeteksi (FR-06)
- Mencatat riwayat deteksi ke database SQLite labguard.db (FR-08)
"""

import cv2
import time
from pathlib import Path
from ultralytics import YOLO

from color_verifier import analyze_purple_color
from database import init_db, log_detection

def run_realtime_detection(source=0, conf_threshold=0.45):
    weights_path = Path(__file__).resolve().parent / "runs" / "detect" / "train" / "weights" / "best.pt"
    if not weights_path.exists():
        print(f"Error: Model bobot {weights_path} tidak ditemukan!")
        return

    # Inisialisasi Database
    init_db()

    print("=" * 68)
    print(" LABGUARD PNL - SISTEM MONITORING KEPATUHAN JAS LABORATORIUM")
    print(" Politeknik Negeri Lhokseumawe • YOLOv8 + Segmentasi Warna HSV")
    print(" Tekan tombol 'q' pada jendela tampilan kamera untuk berhenti.")
    print("=" * 68)

    model = YOLO(str(weights_path))
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Tidak dapat membuka sumber video / kamera {source}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()
    last_log_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame kamera.")
            break

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        h, w = frame.shape[:2]
        results = model.predict(frame, conf=conf_threshold, verbose=False)[0]

        detected_count = 0
        best_conf = 0.0
        best_purple_pct = 0.0

        for box in results.boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy
            c = float(box.conf[0])

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            crop = frame[y1:y2, x1:x2]
            is_purple, purple_pct, _ = analyze_purple_color(crop)

            if is_purple:
                detected_count += 1
                if c > best_conf:
                    best_conf = c
                    best_purple_pct = purple_pct

                color = (204, 50, 153)  # Magenta/Purple BGR
                label = f"Menggunakan Jas Lab {c:.0%} | HSV: {purple_pct:.0f}%"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - 25)), (x1 + lw + 6, max(25, y1)), color, -1)
                cv2.putText(frame, label, (x1 + 3, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                color = (0, 0, 240)  # Merah (Bukan Ungu PNL)
                label = f"Tidak Menggunakan Jas Lab (Ungu: {purple_pct:.1f}%)"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + lw + 6, max(22, y1)), color, -1)
                cv2.putText(frame, label, (x1 + 3, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Status Monitoring & Warning Banner (PRD FR-05 & FR-06)
        if detected_count > 0:
            status_text = f"STATUS: MENGGUNAKAN JAS LAB | FPS: {fps:.1f}"
            banner_color = (0, 180, 0) # Green BGR
        else:
            status_text = f"PERINGATAN: TIDAK MENGGUNAKAN JAS LAB! | FPS: {fps:.1f}"
            banner_color = (0, 0, 220) # Red BGR

        cv2.rectangle(frame, (0, 0), (w, 42), banner_color, -1)
        cv2.putText(frame, status_text, (20, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Logging Periodik ke Database SQLite (Setiap 5 detik)
        if curr_time - last_log_time >= 5.0:
            last_log_time = curr_time
            status_str = "Jas Lab Terdeteksi" if detected_count > 0 else "Jas Lab Tidak Terdeteksi"
            log_detection(
                status=status_str,
                confidence=best_conf,
                purple_pct=best_purple_pct,
                source_type="Webcam",
                details=f"Monitoring Kamera: {detected_count} jas lab terdeteksi"
            )

        cv2.imshow("LabGuard PNL - Monitoring Kamera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Monitoring LabGuard PNL selesai.")

if __name__ == "__main__":
    run_realtime_detection(source=0, conf_threshold=0.45)
