import os
import sys
import tempfile
from pathlib import Path

# Fix matplotlib cache dir on Windows
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import torch
from ultralytics import YOLO

def main():
    print("=" * 65)
    print(" YOLOv8 Training & Evaluation Pipeline")
    print(" Studi Kasus: Deteksi Jas Lab Ungu Politeknik Negeri Lhokseumawe")
    print("=" * 65)

    # 1. Environment & Hardware Verification
    cuda_available = torch.cuda.is_available()
    device = 0 if cuda_available else "cpu"
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"
    print(f"[Hardware] Device: {device_name} (device={device})")

    project_root = Path(__file__).resolve().parent
    data_yaml = str(project_root / "data.yaml")
    weights_path = str(project_root / "yolov8n.pt")

    print(f"[Dataset] data.yaml: {data_yaml}")
    print(f"[Weights] Pretrained model: {weights_path}")
    print(f"[Hyperparameters] Epochs: 100, Imgsz: 640, Batch: 16, Patience: 20")

    # 2. Initialize Model
    model = YOLO(weights_path)

    # 3. Training Process
    print("\n" + "=" * 65)
    print(" Memulai Proses Training (100 Epochs, Patience 20, Batch 16)...")
    print("=" * 65)

    try:
        train_results = model.train(
            data=data_yaml,
            epochs=100,
            imgsz=640,
            batch=16,
            patience=20,
            device=device,
            workers=2,
            project=str(project_root / "runs" / "detect"),
            name="train_jaslab",
            exist_ok=True,
            plots=True,
            verbose=True,
        )
    except torch.cuda.OutOfMemoryError:
        print("[Warning] VRAM tidak mencukupi untuk batch 16, menyesuaikan ke batch 8...")
        torch.cuda.empty_cache()
        train_results = model.train(
            data=data_yaml,
            epochs=100,
            imgsz=640,
            batch=8,
            patience=20,
            device=device,
            workers=2,
            project=str(project_root / "runs" / "detect"),
            name="train_jaslab",
            exist_ok=True,
            plots=True,
            verbose=True,
        )

    best_weight = project_root / "runs" / "detect" / "train_jaslab" / "weights" / "best.pt"
    print("\n" + "=" * 65)
    print(f" [SUCCESS] Training selesai! Model terbaik: {best_weight}")
    print("=" * 65)

    # 4. Evaluation on Testing Dataset
    print("\n" + "=" * 65)
    print(" Menjalankan Evaluasi Menggunakan Dataset Testing...")
    print("=" * 65)

    best_model = YOLO(str(best_weight))
    metrics = best_model.val(
        data=data_yaml,
        split="test",
        imgsz=640,
        device=device,
        plots=True,
        project=str(project_root / "runs" / "detect"),
        name="val_test",
        exist_ok=True,
    )

    # Precision, Recall, mAP50, mAP50-95
    p = metrics.box.mp
    r = metrics.box.mr
    map50 = metrics.box.map50
    map50_95 = metrics.box.map

    print("\n" + "=" * 65)
    print(" HASIL EVALUASI MODEL (DATASET TESTING):")
    print("-" * 65)
    print(f"  * Precision (P) : {p:.4f} ({p * 100:.2f}%)")
    print(f"  * Recall (R)    : {r:.4f} ({r * 100:.2f}%)")
    print(f"  * mAP@50        : {map50:.4f} ({map50 * 100:.2f}%)")
    print(f"  * mAP@50-95     : {map50_95:.4f} ({map50_95 * 100:.2f}%)")
    print("=" * 65)

    # 5. Inference on Test Images
    print("\n" + "=" * 65)
    print(" Pengujian Deteksi Jas Lab Ungu Pada Gambar Test Split...")
    print("=" * 65)

    test_images_dir = project_root / "test" / "images"
    pred_dir = project_root / "runs" / "detect" / "predict_test"
    inference_results = best_model.predict(
        source=str(test_images_dir),
        conf=0.25,
        save=True,
        project=str(project_root / "runs" / "detect"),
        name="predict_test",
        exist_ok=True,
        device=device,
    )

    print(f"[Hasil Prediksi Test] Tersimpan di: {pred_dir}")
    for i, res in enumerate(inference_results):
        boxes = res.boxes
        num_boxes = len(boxes) if boxes is not None else 0
        conf_scores = [f"{float(c):.2f}" for c in boxes.conf] if num_boxes > 0 else []
        print(f"  [{i+1}/{len(inference_results)}] {Path(res.path).name} -> Terdeteksi: {num_boxes} jas lab (Conf: {', '.join(conf_scores) if conf_scores else 'None'})")

    # 6. Inference on New Unseen Images (from jaslab folder if present)
    jaslab_dir = project_root.parent / "jaslab"
    if jaslab_dir.exists():
        new_samples = list(jaslab_dir.glob("*.jpg"))[:5]
        if new_samples:
            print("\n" + "=" * 65)
            print(" Pengujian Deteksi Pada Gambar Baru (Folder jaslab)...")
            print("=" * 65)
            new_pred_dir = project_root / "runs" / "detect" / "predict_new"
            new_results = best_model.predict(
                source=[str(p) for p in new_samples],
                conf=0.25,
                save=True,
                project=str(project_root / "runs" / "detect"),
                name="predict_new",
                exist_ok=True,
                device=device,
            )
            print(f"[Hasil Prediksi Gambar Baru] Tersimpan di: {new_pred_dir}")
            for i, res in enumerate(new_results):
                boxes = res.boxes
                num_boxes = len(boxes) if boxes is not None else 0
                conf_scores = [f"{float(c):.2f}" for c in boxes.conf] if num_boxes > 0 else []
                print(f"  [{i+1}/{len(new_results)}] {Path(res.path).name} -> Terdeteksi: {num_boxes} jas lab (Conf: {', '.join(conf_scores) if conf_scores else 'None'})")

    # 7. Summary of Plot Artifacts
    train_dir = project_root / "runs" / "detect" / "train_jaslab"
    print("\n" + "=" * 65)
    print(" LOKASI GRAFIK HASIL TRAINING & VALIDASI:")
    print("-" * 65)
    plots = ["results.png", "confusion_matrix.png", "confusion_matrix_normalized.png", "F1_curve.png", "PR_curve.png", "P_curve.png", "R_curve.png"]
    for p in plots:
        pf = train_dir / p
        if pf.exists():
            print(f"  * {p}: {pf}")
    print("=" * 65)
    print("\nSeluruh tahapan pipeline selesai dengan sukses!")

if __name__ == "__main__":
    main()
