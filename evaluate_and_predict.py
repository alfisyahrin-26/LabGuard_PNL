import os
import sys
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import torch
from ultralytics import YOLO

def main():
    project_root = Path(__file__).resolve().parent
    data_yaml = str(project_root / "data.yaml")
    best_weight = project_root / "runs" / "detect" / "train" / "weights" / "best.pt"

    print("=" * 65)
    print(" EVALUASI & PENGUJIAN MODEL DETEKSI JAS LAB UNGU (PNL)")
    print("=" * 65)
    print(f"[Model Weight] {best_weight}")

    cuda_available = torch.cuda.is_available()
    device = 0 if cuda_available else "cpu"
    print(f"[Device] Using: {'GPU (RTX 3050 Ti)' if cuda_available else 'CPU'}")

    model = YOLO(str(best_weight))

    # 1. Evaluate on Validation Set
    print("\n--- 1. Evaluasi pada Dataset Validation (17 gambar) ---")
    val_metrics = model.val(
        data=data_yaml,
        split="val",
        imgsz=640,
        device=device,
        project=str(project_root / "runs" / "detect"),
        name="val",
        exist_ok=True,
    )
    val_p = val_metrics.box.mp
    val_r = val_metrics.box.mr
    val_map50 = val_metrics.box.map50
    val_map50_95 = val_metrics.box.map
    print(f"  * Validation Precision (P) : {val_p:.4f} ({val_p*100:.2f}%)")
    print(f"  * Validation Recall (R)    : {val_r:.4f} ({val_r*100:.2f}%)")
    print(f"  * Validation mAP@50        : {val_map50:.4f} ({val_map50*100:.2f}%)")
    print(f"  * Validation mAP@50-95     : {val_map50_95:.4f} ({val_map50_95*100:.2f}%)")

    # 2. Evaluate on Testing Set
    print("\n--- 2. Evaluasi pada Dataset Testing (8 gambar) ---")
    test_metrics = model.val(
        data=data_yaml,
        split="test",
        imgsz=640,
        device=device,
        project=str(project_root / "runs" / "detect"),
        name="test",
        exist_ok=True,
    )
    test_p = test_metrics.box.mp
    test_r = test_metrics.box.mr
    test_map50 = test_metrics.box.map50
    test_map50_95 = test_metrics.box.map
    print(f"  * Testing Precision (P)    : {test_p:.4f} ({test_p*100:.2f}%)")
    print(f"  * Testing Recall (R)       : {test_r:.4f} ({test_r*100:.2f}%)")
    print(f"  * Testing mAP@50           : {test_map50:.4f} ({test_map50*100:.2f}%)")
    print(f"  * Testing mAP@50-95        : {test_map50_95:.4f} ({test_map50_95*100:.2f}%)")

    # 3. Inference on Test Split Images
    print("\n--- 3. Pengujian Deteksi pada Dataset Test (test/images) ---")
    test_images_dir = project_root / "test" / "images"
    test_preds = model.predict(
        source=str(test_images_dir),
        conf=0.25,
        save=True,
        project=str(project_root / "runs" / "detect"),
        name="predict_test",
        exist_ok=True,
        device=device,
    )
    for i, res in enumerate(test_preds):
        boxes = res.boxes
        num_boxes = len(boxes) if boxes is not None else 0
        conf_scores = [f"{float(c):.2f}" for c in boxes.conf] if num_boxes > 0 else []
        print(f"  [{i+1}/{len(test_preds)}] {Path(res.path).name} -> {num_boxes} Jas Lab terdeteksi (Conf: {', '.join(conf_scores) if conf_scores else 'None'})")

    # 4. Inference on New Real-World Images (jaslab folder)
    jaslab_dir = project_root.parent / "jaslab"
    if jaslab_dir.exists():
        new_samples = sorted(list(jaslab_dir.glob("*.jpg")))[:6]
        if new_samples:
            print("\n--- 4. Pengujian Deteksi pada Gambar Baru (Real-World jaslab folder) ---")
            new_preds = model.predict(
                source=[str(p) for p in new_samples],
                conf=0.25,
                save=True,
                project=str(project_root / "runs" / "detect"),
                name="predict_new",
                exist_ok=True,
                device=device,
            )
            for i, res in enumerate(new_preds):
                boxes = res.boxes
                num_boxes = len(boxes) if boxes is not None else 0
                conf_scores = [f"{float(c):.2f}" for c in boxes.conf] if num_boxes > 0 else []
                print(f"  [{i+1}/{len(new_preds)}] {Path(res.path).name} -> {num_boxes} Jas Lab terdeteksi (Conf: {', '.join(conf_scores) if conf_scores else 'None'})")

    print("\n" + "=" * 65)
    print(" Selesai! Semua evaluasi dan prediksi berhasil dijalankan.")
    print("=" * 65)

if __name__ == "__main__":
    main()

