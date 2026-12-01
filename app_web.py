import os
import sys
import time
import base64
import tempfile
import csv
import io
import threading
from pathlib import Path
from datetime import datetime

# Matplotlib cache fix
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import cv2
import numpy as np
import torch
from flask import Flask, render_template, request, jsonify, Response, send_from_directory
from werkzeug.utils import secure_filename

from database import init_db, log_detection, get_history, get_summary_stats, clear_history
from two_stage_detector import TwoStageLabGuard

# Initialize Database
init_db()

app = Flask(__name__, template_folder="templates")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

@app.after_request
def add_no_cache_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response

PROJECT_ROOT = Path(__file__).resolve().parent

# Initialize Two-Stage Detector
detector = TwoStageLabGuard()

# Webcam global state
webcam_cap = None
last_webcam_log_time = 0

# CCTV / Video file monitoring state
VIDEO_UPLOAD_DIR = Path(tempfile.gettempdir()) / "labguard_videos"
VIDEO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
video_state_lock = threading.Lock()
video_state = {
    "path": None,
    "filename": "",
    "width": 0,
    "height": 0,
    "fps": 20.0,
    "total_frames": 0,
    "playing": False,
    "stop_requested": False,
    "finished": False,
    "frame_idx": 0,
    "status": "Area Pemantauan Kosong",
    "warning_message": None,
    "total_persons": 0,
    "compliant_persons": 0,
    "holding_persons": 0,
    "violating_persons": 0,
    "stream_fps": 0.0,
}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/static_results/<path:filename>")
def static_results(filename):
    train_dir = PROJECT_ROOT / "runs" / "detect" / "train"
    return send_from_directory(train_dir, filename)

@app.route("/api/training-log")
def api_training_log():
    train_dir = PROJECT_ROOT / "runs" / "detect" / "train"
    csv_path = train_dir / "results.csv"
    args_path = train_dir / "args.yaml"

    if not csv_path.exists():
        return jsonify({"success": False, "error": "File results.csv tidak ditemukan."}), 404

    epochs = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {k.strip(): v.strip() for k, v in row.items() if k}
            epochs.append({
                "epoch": int(float(clean.get("epoch", 0))),
                "time_s": float(clean.get("time", 0)),
                "box_loss": float(clean.get("train/box_loss", 0)),
                "cls_loss": float(clean.get("train/cls_loss", 0)),
                "dfl_loss": float(clean.get("train/dfl_loss", 0)),
                "precision": float(clean.get("metrics/precision(B)", 0)),
                "recall": float(clean.get("metrics/recall(B)", 0)),
                "map50": float(clean.get("metrics/mAP50(B)", 0)),
                "map50_95": float(clean.get("metrics/mAP50-95(B)", 0)),
                "val_box_loss": float(clean.get("val/box_loss", 0)),
                "val_cls_loss": float(clean.get("val/cls_loss", 0)),
                "val_dfl_loss": float(clean.get("val/dfl_loss", 0)),
            })

    best_epoch_num = max(epochs, key=lambda x: x["map50_95"])["epoch"] if epochs else None

    config = {}
    if args_path.exists():
        import yaml
        with open(args_path, "r", encoding="utf-8") as af:
            raw_cfg = yaml.safe_load(af) or {}
        config = {
            "optimizer": raw_cfg.get("optimizer", "SGD"),
            "epochs_target": raw_cfg.get("epochs", 80),
            "epochs_completed": len(epochs),
            "best_epoch": best_epoch_num,
            "batch": raw_cfg.get("batch", 16),
            "imgsz": raw_cfg.get("imgsz", 640),
            "lr0": raw_cfg.get("lr0", 0.0025),
            "patience": raw_cfg.get("patience", 20),
            "dataset": Path(str(raw_cfg.get("data", "data.yaml"))).name,
        }

    return jsonify({"success": True, "config": config, "epochs": epochs})

@app.route("/api/training-log/export")
def api_export_training_log():
    train_dir = PROJECT_ROOT / "runs" / "detect" / "train"
    return send_from_directory(
        train_dir,
        "results.csv",
        as_attachment=True,
        download_name="LabGuard_PNL_Training_Log.csv"
    )

@app.route("/api/summary")
def api_summary():
    stats = get_summary_stats()
    return jsonify(stats)

@app.route("/api/history")
def api_history():
    history = get_history(limit=50)
    return jsonify(history)

@app.route("/api/history/clear", methods=["POST"])
def api_clear_history():
    clear_history()
    return jsonify({"success": True, "message": "Riwayat deteksi berhasil dibersihkan."})

@app.route("/api/history/export")
def api_export_history():
    history = get_history(limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp", "Status", "Confidence (%)", "Kepadatan Ungu (%)", "Sumber", "Keterangan"])
    for row in history:
        writer.writerow([
            row["id"],
            row["timestamp"],
            row["status"],
            f"{row['confidence']*100:.1f}",
            f"{row['purple_pct']:.1f}",
            row["source_type"],
            row["details"]
        ])
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment;filename=LabGuard_PNL_History_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"}
    )

@app.route("/api/sample/<sample_key>")
def get_sample(sample_key):
    sample_mapping = {
        "sample1": PROJECT_ROOT.parent / "jaslab" / "20261110_105505.jpg",
        "sample2": PROJECT_ROOT.parent / "jaslab" / "20261110_105510.jpg",
        "sample3": PROJECT_ROOT.parent / "jaslab" / "20261110_105513.jpg",
        "sample4": PROJECT_ROOT / "test" / "images" / "20261110_105534_jpg.rf.161e9b0f78ee771de47af9a234f4a6d4.jpg",
        "sample5": PROJECT_ROOT / "test" / "images" / "20261110_105821_jpg.rf.76ea0bff089db304d445d9c1b759b9c9.jpg",
        "sample_violation": PROJECT_ROOT / "debug_crop.jpg",
    }
    img_path = sample_mapping.get(sample_key)
    if not img_path or not img_path.exists():
        return jsonify({"error": "Sample image not found"}), 404

    with open(img_path, "rb") as f:
        img_bytes = f.read()
    b64 = f"data:image/jpeg;base64,{base64.b64encode(img_bytes).decode('utf-8')}"
    return jsonify({"image": b64, "filename": img_path.name})

@app.route("/api/detect", methods=["POST"])
def detect_image():
    """
    Two-Stage Detection API:
    Tahap 1: Deteksi Person
    Tahap 2: Korelasi Spasial Jas Lab pada Torso & Verifikasi Warna Ungu HSV
    """
    try:
        data = request.get_json()
        image_data = data.get("image", "")
        conf = float(data.get("conf", 0.35))
        use_tta = bool(data.get("tta", False))

        if "," in image_data:
            image_data = image_data.split(",")[1]

        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"success": False, "error": "Format gambar tidak valid"}), 400

        t0 = time.time()
        annotated_img, overall_status, warning_msg, persons, coats, stats = detector.detect(
            img, person_conf=0.40, coat_conf=conf, use_tta=use_tta
        )
        speed_ms = (time.time() - t0) * 1000.0

        # Rincian deteksi untuk respon JSON
        detections_list = []
        confidences = []
        purple_percentages = []

        for idx, p in enumerate(persons):
            coat = p.get("matched_coat")
            c_conf = coat["conf"] if coat else 0.0
            if c_conf > 0:
                confidences.append(c_conf)
                purple_percentages.append(p["purple_pct"])

            detections_list.append({
                "person_id": idx + 1,
                "bbox": p["bbox"],
                "status": p["status"],
                "label": p["label"],
                "confidence": c_conf,
                "purple_pct": p["purple_pct"],
                "is_compliant": (p["status"] == "WEARING")
            })

        max_conf = max(confidences) if confidences else 0.0
        avg_purple = float(np.mean(purple_percentages)) if purple_percentages else 0.0

        # Logging ke Database SQLite (FR-08)
        details_log = f"Two-Stage: {stats['compliant_persons']}/{stats['total_persons']} orang patuh jas lab"
        log_detection(
            status=overall_status,
            confidence=max_conf,
            purple_pct=avg_purple,
            source_type="Foto",
            details=details_log
        )

        # Encode gambar hasil ke base64
        _, buffer = cv2.imencode(".jpg", annotated_img)
        annotated_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"

        return jsonify({
            "success": True,
            "status": overall_status,
            "warning_message": warning_msg,
            "annotated_image": annotated_b64,
            "detections_count": stats["compliant_persons"],
            "total_persons": stats["total_persons"],
            "violating_persons": stats["violating_persons"],
            "holding_persons": stats["holding_persons"],
            "detections": detections_list,
            "avg_confidence": max_conf,
            "avg_purple_pct": avg_purple,
            "speed_ms": speed_ms,
            "summary": get_summary_stats()
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

def _draw_status_banner(annotated_frame, stats):
    """Menggambar banner status kepatuhan di bagian atas frame video."""
    h, w = annotated_frame.shape[:2]
    if stats["total_persons"] == 0:
        status_text = "STATUS: AREA PEMANTAUAN KOSONG"
        banner_color = (80, 80, 80)
    elif stats["compliant_persons"] == stats["total_persons"] and stats["compliant_persons"] > 0:
        status_text = f"STATUS: MENGGUNAKAN JAS LAB ({stats['compliant_persons']} ORANG)"
        banner_color = (0, 180, 0)
    elif stats["holding_persons"] > 0 and stats["compliant_persons"] == 0:
        status_text = "PERINGATAN: TIDAK MENGGUNAKAN JAS LAB (DIPEGANG/DISANGKUT)!"
        banner_color = (0, 165, 255)
    else:
        status_text = f"PERINGATAN: {stats['violating_persons']} ORANG TIDAK MENGGUNAKAN JAS LAB!"
        banner_color = (0, 0, 220)

    cv2.rectangle(annotated_frame, (0, 0), (w, 40), banner_color, -1)
    cv2.putText(annotated_frame, status_text, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

def _load_video_metadata(video_path: Path):
    """Membaca metadata resolusi, FPS, dan jumlah frame video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 20.0),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return meta

@app.route("/api/video/upload", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"success": False, "error": "Berkas video tidak ditemukan."}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"success": False, "error": "Nama berkas kosong."}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        return jsonify({"success": False, "error": f"Format tidak didukung ({ext}). Gunakan MP4/AVI/MOV/MKV/WEBM."}), 400

    safe_name = secure_filename(f.filename) or f"cctv_{int(time.time())}{ext}"
    save_path = VIDEO_UPLOAD_DIR / f"{int(time.time())}_{safe_name}"
    f.save(str(save_path))

    meta = _load_video_metadata(save_path)
    if meta is None or meta["total_frames"] <= 0:
        save_path.unlink(missing_ok=True)
        return jsonify({"success": False, "error": "Berkas video tidak dapat dibaca oleh OpenCV."}), 400

    with video_state_lock:
        video_state.update({
            "path": str(save_path),
            "filename": f.filename,
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "total_frames": meta["total_frames"],
            "playing": False,
            "stop_requested": True,
            "finished": False,
            "frame_idx": 0,
        })
    return jsonify({"success": True, "filename": f.filename, **meta})

@app.route("/api/video/sample/cctv", methods=["POST"])
def load_sample_cctv():
    candidates = [
        PROJECT_ROOT / "output.mp4",
        PROJECT_ROOT.parent / "output.mp4",
    ]
    sample_path = next((p for p in candidates if p.exists()), None)
    if sample_path is None:
        return jsonify({"success": False, "error": "Sampel video CCTV (output.mp4) tidak ditemukan."}), 404

    meta = _load_video_metadata(sample_path)
    if meta is None:
        return jsonify({"success": False, "error": "Gagal membaca sampel video CCTV."}), 500

    with video_state_lock:
        video_state.update({
            "path": str(sample_path),
            "filename": f"{sample_path.name} (Sampel CCTV POV)",
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "total_frames": meta["total_frames"],
            "playing": False,
            "stop_requested": True,
            "finished": False,
            "frame_idx": 0,
        })
    return jsonify({"success": True, "filename": video_state["filename"], **meta})

@app.route("/api/video/status")
def api_video_status():
    with video_state_lock:
        total = max(1, video_state["total_frames"])
        return jsonify({
            "loaded": video_state["path"] is not None,
            "filename": video_state["filename"],
            "playing": video_state["playing"],
            "finished": video_state["finished"],
            "frame_idx": video_state["frame_idx"],
            "total_frames": video_state["total_frames"],
            "progress_pct": round((video_state["frame_idx"] / total) * 100.0, 1),
            "status": video_state["status"],
            "warning_message": video_state["warning_message"],
            "total_persons": video_state["total_persons"],
            "compliant_persons": video_state["compliant_persons"],
            "holding_persons": video_state["holding_persons"],
            "violating_persons": video_state["violating_persons"],
            "stream_fps": round(video_state["stream_fps"], 1),
        })

@app.route("/api/video/stop", methods=["POST"])
def api_video_stop():
    with video_state_lock:
        video_state["stop_requested"] = True
        video_state["playing"] = False
    return jsonify({"success": True})

def generate_video_file_frames(coat_conf=0.35, loop=False):
    """Streaming deteksi Two-Stage dari berkas video CCTV / rekaman MP4."""
    with video_state_lock:
        video_path = video_state["path"]
        filename = video_state["filename"]
        if not video_path or not Path(video_path).exists():
            return
        video_state["stop_requested"] = False
        video_state["playing"] = True
        video_state["finished"] = False
        video_state["frame_idx"] = 0

    cap = cv2.VideoCapture(video_path)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    frame_interval = 1.0 / max(1.0, min(src_fps, 30.0))
    last_log_time = 0.0
    frame_idx = 0

    try:
        while True:
            with video_state_lock:
                if video_state["stop_requested"] or video_state["path"] != video_path:
                    break

            t_start = time.time()
            ok, frame = cap.read()
            if not ok:
                if loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    continue
                with video_state_lock:
                    video_state["finished"] = True
                    video_state["playing"] = False
                break

            frame_idx += 1
            annotated, overall_status, warning_msg, persons, coats, stats = detector.detect(
                frame, person_conf=0.40, coat_conf=coat_conf, use_tta=False
            )
            _draw_status_banner(annotated, stats)

            proc_dt = time.time() - t_start
            cur_fps = 1.0 / max(1e-4, proc_dt)

            with video_state_lock:
                video_state.update({
                    "frame_idx": frame_idx,
                    "status": overall_status,
                    "warning_message": warning_msg,
                    "total_persons": stats["total_persons"],
                    "compliant_persons": stats["compliant_persons"],
                    "holding_persons": stats["holding_persons"],
                    "violating_persons": stats["violating_persons"],
                    "stream_fps": min(cur_fps, src_fps) if proc_dt < frame_interval else cur_fps,
                })

            now = time.time()
            if now - last_log_time >= 5.0 and stats["total_persons"] > 0:
                last_log_time = now
                best_c = max([c["conf"] for c in coats]) if coats else 0.0
                best_p = max([c["purple_pct"] for c in coats]) if coats else 0.0
                log_detection(
                    status=overall_status,
                    confidence=best_c,
                    purple_pct=best_p,
                    source_type="Video CCTV",
                    details=f"{filename} (Frame {frame_idx}): {stats['compliant_persons']}/{stats['total_persons']} patuh"
                )

            _, buffer = cv2.imencode(".jpg", annotated)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

            sleep_dt = frame_interval - (time.time() - t_start)
            if sleep_dt > 0:
                time.sleep(sleep_dt)
    finally:
        cap.release()
        with video_state_lock:
            if video_state["path"] == video_path:
                video_state["playing"] = False

@app.route("/video_file_feed")
def video_file_feed():
    conf = float(request.args.get("conf", 0.35))
    loop = request.args.get("loop", "0") == "1"
    return Response(
        generate_video_file_frames(coat_conf=conf, loop=loop),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

def generate_webcam_frames():
    """
    Streaming video webcam dengan Two-Stage Person Detection & HSV Analysis.
    """
    global webcam_cap, last_webcam_log_time
    webcam_cap = cv2.VideoCapture(0)
    webcam_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    webcam_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            success, frame = webcam_cap.read()
            if not success:
                break

            annotated_frame, overall_status, warning_msg, persons, coats, stats = detector.detect(
                frame, person_conf=0.40, coat_conf=0.35, use_tta=False
            )
            _draw_status_banner(annotated_frame, stats)

            # Periodic Database Logging (setiap 5 detik)
            current_time = time.time()
            if current_time - last_webcam_log_time >= 5.0 and stats["total_persons"] > 0:
                last_webcam_log_time = current_time
                best_c = max([c["conf"] for c in coats]) if coats else 0.0
                best_p = max([c["purple_pct"] for c in coats]) if coats else 0.0
                log_detection(
                    status=overall_status,
                    confidence=best_c,
                    purple_pct=best_p,
                    source_type="Webcam",
                    details=f"Webcam: {stats['compliant_persons']}/{stats['total_persons']} orang memakai jas lab"
                )

            ret, buffer = cv2.imencode(".jpg", annotated_frame)
            frame_bytes = buffer.tobytes()

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
    finally:
        if webcam_cap is not None:
            webcam_cap.release()

@app.route("/video_feed")
def video_feed():
    return Response(generate_webcam_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n" + "=" * 68)
    print(f" LabGuard PNL - Web Monitoring Dashboard (Two-Stage Person Detection)")
    print(f" Berjalan pada: http://localhost:{port}")
    print(f" Menghubungkan Deteksi Person + Jas Lab Ungu PNL")
    print("=" * 68 + "\n")
    app.run(host="127.0.0.1", port=port, debug=False)
