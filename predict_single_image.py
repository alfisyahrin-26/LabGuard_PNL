import sys
from pathlib import Path
from ultralytics import YOLO

def predict_image(image_path, conf=0.5):
    project_root = Path(__file__).resolve().parent
    weights_path = project_root / "runs" / "detect" / "train" / "weights" / "best.pt"
    
    if not weights_path.exists():
        print(f"Error: Model {weights_path} tidak ditemukan.")
        return

    model = YOLO(str(weights_path))
    results = model.predict(source=str(image_path), conf=conf, save=True, project=str(project_root / "runs" / "detect"), name="predict_custom", exist_ok=True)
    
    for r in results:
        boxes = r.boxes
        n = len(boxes) if boxes is not None else 0
        print(f"\n[HASIL MONITORING LABGUARD PNL]")
        print(f"Gambar: {image_path}")
        print(f"Status: {'Menggunakan Jas Lab' if n > 0 else 'Tidak Menggunakan Jas Lab'}")
        if n > 0:
            for idx, (b, c) in enumerate(zip(boxes.xyxy, boxes.conf)):
                print(f"  - Subjek #{idx+1} [Menggunakan Jas Lab]: Bounding Box={b.tolist()}, Confidence={float(c):.2%}")
        else:
            print("  - Peringatan: Tidak Menggunakan Jas Lab!")
        print(f"Hasil visual disimpan di folder: {project_root / 'runs' / 'detect' / 'predict_custom'}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # Default test image jika parameter tidak disertakan
        img_path = Path(__file__).resolve().parent.parent / "jaslab" / "20261110_105505.jpg"
    
    predict_image(img_path)

