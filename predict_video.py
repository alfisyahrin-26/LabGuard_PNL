"""
LabGuard PNL - Video File Monitoring Processor (Two-Stage Person-First)
Memproses rekaman video/CCTV, mendeteksi orang dan kepatuhan pemakaian jas lab ungu PNL,
lalu menyimpan rekaman video beranotasi beserta ringkasan log ke SQLite.
"""

import cv2
import time
from pathlib import Path

from two_stage_detector import TwoStageLabGuard
from database import init_db, log_detection


def process_video(video_path, output_path=None, conf=0.35):
    project_root = Path(__file__).resolve().parent
    video_file = Path(video_path)
    if not video_file.exists():
        print(f"Error: File video {video_path} tidak ditemukan.")
        return

    init_db()

    if output_path is None:
        output_dir = project_root / "runs" / "detect" / "predict_video"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"LabGuard_{video_file.name}"

    detector = TwoStageLabGuard()
    cap = cv2.VideoCapture(str(video_file))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx = 0
    t0 = time.time()
    compliant_frames = 0
    best_conf = 0.0
    best_purple_pct = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        annotated, overall_status, _, _, coats, stats = detector.detect(
            frame, person_conf=0.40, coat_conf=conf, use_tta=False
        )

        if stats["compliant_persons"] > 0:
            compliant_frames += 1
        for c in coats:
            if c["conf"] > best_conf:
                best_conf = c["conf"]
            if c["purple_pct"] > best_purple_pct:
                best_purple_pct = c["purple_pct"]

        if stats["total_persons"] == 0:
            status_text = "STATUS: AREA PEMANTAUAN KOSONG"
            banner_color = (80, 80, 80)
        elif stats["compliant_persons"] == stats["total_persons"]:
            status_text = f"STATUS: MENGGUNAKAN JAS LAB ({stats['compliant_persons']} ORANG)"
            banner_color = (0, 180, 0)
        else:
            status_text = f"PERINGATAN: TIDAK MENGGUNAKAN JAS LAB ({stats['violating_persons'] + stats['holding_persons']} ORANG)"
            banner_color = (0, 0, 220)

        cv2.rectangle(annotated, (0, 0), (width, 38), banner_color, -1)
        cv2.putText(annotated, status_text, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.write(annotated)

        if frame_idx % 30 == 0 or frame_idx == total_frames:
            elapsed = time.time() - t0
            cur_fps = frame_idx / elapsed if elapsed > 0 else 0
            print(f"  Frame {frame_idx}/{total_frames} ({frame_idx/max(1,total_frames)*100:.1f}%) - {cur_fps:.1f} FPS")

    cap.release()
    out.release()

    overall = "Menggunakan Jas Lab" if compliant_frames > (total_frames * 0.1) else "Tidak Menggunakan Jas Lab"
    log_detection(
        status=overall,
        confidence=best_conf,
        purple_pct=best_purple_pct,
        source_type="Video CCTV",
        details=f"Video: {video_file.name} ({compliant_frames}/{total_frames} frame patuh)"
    )
    print(f"Selesai! Video hasil tersimpan di: {output_path}")


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "output.mp4")
    process_video(src)
