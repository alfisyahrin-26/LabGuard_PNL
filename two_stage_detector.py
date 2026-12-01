"""
Two-Stage Person-First & Lab-Coat Detection Module for LabGuard PNL
------------------------------------------------------------------
Tahap 1: Deteksi Manusia (Person Detection) terlebih dahulu menggunakan YOLOv8
Tahap 2: Deteksi Jas Lab (Lab-Coat) pada area frame & per-person crop + Verifikasi Pakai

Mencegah deteksi palsu (False Positive):
1. Membedakan jas lab yang benar-benar DIPAKAI di badan (menutupi dada & kedua bahu,
   termasuk sudut kamera close-up / CCTV atas) vs HANYA DIPEGANG di tangan / pinggang.
2. Membedakan jas lab yang HANYA DISANGKUTKAN DI SATU BAHU (asimetri sisi kiri-kanan).
3. Membedakan jas lab yang tergeletak di kursi/meja tanpa orang (wajib valid ungu HSV).
4. Mendeteksi mahasiswa di area lab yang tidak memakai jas lab (Pelanggaran K3).
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO

from color_verifier import analyze_purple_color


class TwoStageLabGuard:
    def __init__(self, person_model_path=None, coat_model_path=None, device=None):
        project_root = Path(__file__).resolve().parent

        if person_model_path is None:
            person_model_path = project_root / "yolov8n.pt"
        if coat_model_path is None:
            coat_model_path = project_root / "runs" / "detect" / "train" / "weights" / "best.pt"

        if device is None:
            device = 0 if torch.cuda.is_available() else "cpu"

        self.device = device
        print(f"[TwoStageLabGuard] Loading Person Model from: {person_model_path}")
        self.person_model = YOLO(str(person_model_path))
        print(f"[TwoStageLabGuard] Loading Lab-Coat Model from: {coat_model_path}")
        self.coat_model = YOLO(str(coat_model_path))
        print(f"[TwoStageLabGuard] Ready on device: {self.device}")

    def compute_overlap(self, boxA, boxB):
        """Menghitung intersection over boxB (proporsi area jas lab yang berada di dalam area orang)."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter_w = max(0, xB - xA)
        inter_h = max(0, yB - yA)
        inter_area = inter_w * inter_h

        boxB_area = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
        return inter_area / boxB_area

    def compute_iou(self, boxA, boxB):
        """Menghitung Intersection over Union (IoU) dua bounding box."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        inter_area = max(0, xB - xA) * max(0, yB - yA)
        if inter_area == 0:
            return 0.0
        areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
        areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
        return inter_area / float(areaA + areaB - inter_area)

    def _verify_worn_on_person(self, img, person_bbox, coat):
        """
        Memverifikasi apakah jas lab benar-benar DIPAKAI di badan (bukan hanya dipegang
        atau disangkutkan di salah satu bahu). Mendukung sudut full-body, duduk di meja,
        maupun close-up webcam/CCTV yang terpotong di tepi bawah frame.
        """
        h_img, w_img = img.shape[:2]
        px1, py1, px2, py2 = person_bbox
        pw = max(1, px2 - px1)
        ph = max(1, py2 - py1)

        cx1, cy1, cx2, cy2 = coat["bbox"]
        c_mid_x_rel = ((cx1 + cx2) / 2.0 - px1) / pw
        c_mid_y_rel = ((cy1 + cy2) / 2.0 - py1) / ph
        cy1_rel = (cy1 - py1) / ph

        # 1. Cek warna ungu strictly pada irisan jas lab yang berada DI DALAM area orang tersebut
        ix1 = max(0, max(px1, cx1))
        iy1 = max(0, max(py1, cy1))
        ix2 = min(w_img, min(px2, cx2))
        iy2 = min(h_img, min(py2, cy2))
        if ix2 <= ix1 or iy2 <= iy1:
            return "NOT_WEARING", "Tidak Menggunakan Jas Lab"
        in_is_purple, in_pct, _ = analyze_purple_color(img[iy1:iy2, ix1:ix2])
        if not in_is_purple:
            return "NOT_PURPLE", f"Tidak Menggunakan Jas Lab (Ungu: {in_pct:.1f}%)"

        # Deteksi apakah subjek terpotong di tepi bawah frame (misal kamera webcam/CCTV jarak dekat)
        is_bottom_clipped = (py2 >= h_img - 12) and (cy2 >= py2 - 16)

        # 2. Cek posisi vertikal: jika bukan close-up terpotong bawah dan mulai terlalu rendah -> dipegang
        if not is_bottom_clipped:
            if cy1_rel > 0.58 or c_mid_y_rel > 0.80 or c_mid_y_rel < 0.10:
                return "HOLDING_ONLY", "Tidak Menggunakan Jas Lab (Hanya Dipegang)"
        else:
            # Pada shot terpotong tepi bawah (hanya kepala + bahu terlihat), jas lab tetap harus di area bahu/bawah
            if cy1_rel > 0.90:
                return "HOLDING_ONLY", "Tidak Menggunakan Jas Lab (Hanya Dipegang)"

        # 3. Cek cakupan horizontal jas lab terhadap area torso orang [15%..85% lebar orang]
        torso_x1 = px1 + 0.15 * pw
        torso_x2 = px2 - 0.15 * pw
        torso_w = max(1.0, torso_x2 - torso_x1)
        horiz_inter = max(0.0, min(float(cx2), torso_x2) - max(float(cx1), torso_x1))
        horiz_coverage = horiz_inter / torso_w

        # 4. Cek simetri warna ungu pada area dada/bahu KIRI vs KANAN di dalam irisan jas lab & torso
        ty1 = max(int(py1 + 0.18 * ph), int(cy1))
        ty2 = min(int(py2), int(cy2)) if is_bottom_clipped else min(int(py1 + 0.82 * ph), int(cy2))
        if ty2 - ty1 < 10:
            ty1 = max(0, int(cy1))
            ty2 = min(h_img, int(cy2))

        lx1 = max(0, int(px1 + 0.12 * pw))
        rx2 = min(w_img, int(px1 + 0.88 * pw))
        mx = int(px1 + 0.50 * pw)

        left_pct, right_pct = 0.0, 0.0
        if ty2 > ty1 and mx > lx1 and rx2 > mx:
            _, left_pct, _ = analyze_purple_color(img[ty1:ty2, lx1:mx])
            _, right_pct, _ = analyze_purple_color(img[ty1:ty2, mx:rx2])

        min_side_pct = min(left_pct, right_pct)
        max_side_pct = max(left_pct, right_pct)

        # Jika jas lab digeser jauh ke satu sisi atau cakupan horizontalnya sempit
        is_off_center = abs(c_mid_x_rel - 0.50) > 0.24
        is_narrow_on_torso = horiz_coverage < 0.55

        # Jas lab dipakai jika menutupi KEDUA sisi dada/bahu secara memadai (bukan satu sisi saja)
        min_req = 4.0 if (is_bottom_clipped and horiz_coverage >= 0.70) else 8.0
        max_req = 12.0 if is_bottom_clipped else 14.0
        has_bilateral_purple = (min_side_pct >= min_req and max_side_pct >= max_req)

        if not has_bilateral_purple or is_off_center or is_narrow_on_torso:
            if cy1_rel <= 0.45 and max_side_pct >= 18.0 and min_side_pct < 8.0 and coat["purple_pct"] >= 18.0:
                return "SHOULDER_DRAPED", "Tidak Menggunakan Jas Lab (Disangkut di Bahu)"
            if cy1_rel <= 0.45 and (is_off_center or is_narrow_on_torso) and coat["purple_pct"] >= 18.0:
                return "SHOULDER_DRAPED", "Tidak Menggunakan Jas Lab (Disangkut di Bahu)"
            return "HOLDING_ONLY", "Tidak Menggunakan Jas Lab (Hanya Dipegang)"

        label = f"Menggunakan Jas Lab {coat['conf']:.0%} (HSV: {coat['purple_pct']:.0f}%)"
        return "WEARING", label

    def detect(self, img, person_conf=0.40, coat_conf=0.35, use_tta=False):
        h, w = img.shape[:2]
        frame_area = max(1, h * w)
        annotated_img = img.copy()

        # TAHAP 1: Deteksi Orang (Person Detection) terlebih dahulu
        p_results = self.person_model.predict(
            img, classes=[0], conf=person_conf, device=self.device, verbose=False
        )[0]
        persons = []
        for box in p_results.boxes:
            b = [int(v) for v in box.xyxy[0].cpu().tolist()]
            px1, py1, px2, py2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
            pw, ph = px2 - px1, py2 - py1
            # Abaikan potongan ekstrem di tepi frame (misal hanya siku/bahu < 75px)
            if (px1 <= 4 or px2 >= w - 4) and pw < 75 and ph < 140:
                continue
            persons.append({
                "bbox": [px1, py1, px2, py2],
                "conf": float(box.conf[0]),
                "matched_coat": None,
                "status": "NOT_WEARING",
                "label": "Tidak Menggunakan Jas Lab",
                "purple_pct": 0.0,
            })

        # TAHAP 2A: Deteksi Jas Lab pada Full Frame & asosiasikan ke masing-masing orang
        c_results = self.coat_model.predict(
            img, conf=coat_conf, augment=use_tta, device=self.device, verbose=False
        )[0]
        coats = []
        for box in c_results.boxes:
            b = [int(v) for v in box.xyxy[0].cpu().tolist()]
            bx1, by1, bx2, by2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
            box_area = (bx2 - bx1) * (by2 - by1)
            if box_area > 0.85 * frame_area:
                continue
            crop = img[by1:by2, bx1:bx2]
            is_purple, purple_pct, _ = analyze_purple_color(crop)

            coats.append({
                "bbox": [bx1, by1, bx2, by2],
                "conf": float(box.conf[0]),
                "is_purple": bool(is_purple),
                "purple_pct": float(purple_pct),
                "assigned_person": None,
            })

        # Asosiasikan deteksi full-frame terlebih dahulu (prioritas conf tertinggi)
        wearing_coat_boxes = []
        for c in sorted(coats, key=lambda x: x["conf"], reverse=True):
            # Abaikan deteksi duplikat / kotak lebar TTA yang menumpuk pada jas yang sudah dipakai orang lain
            if any(self.compute_iou(wb, c["bbox"]) >= 0.30 for wb in wearing_coat_boxes):
                continue

            best_p = None
            best_overlap = 0.0
            for p in persons:
                if p["matched_coat"] is not None:
                    continue
                overlap = self.compute_overlap(p["bbox"], c["bbox"])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_p = p

            if best_p is not None and best_overlap >= 0.40:
                wear_status, wear_label = self._verify_worn_on_person(img, best_p["bbox"], c)
                best_p["status"] = wear_status
                best_p["label"] = wear_label
                best_p["purple_pct"] = c["purple_pct"]
                best_p["matched_coat"] = c
                c["assigned_person"] = best_p
                if wear_status == "WEARING":
                    wearing_coat_boxes.append(c["bbox"])

        # TAHAP 2B: Person-First Crop Fallback untuk orang yang belum terasosiasi jas lab
        # (penting di keramaian / koridor CCTV ketika jas lab terbuka atau tertumpuk)
        assigned_wearing_boxes = [
            p["matched_coat"]["bbox"] for p in persons
            if p["matched_coat"] is not None and p["status"] == "WEARING"
        ]
        for p in persons:
            if p["matched_coat"] is not None:
                continue
            px1, py1, px2, py2 = p["bbox"]
            # Tidak melebar ke samping agar lengan jas tetangga di sebelah tidak ikut masuk crop
            pad_y = int((py2 - py1) * 0.03)
            cx1_p = max(0, px1)
            cy1_p = max(0, py1 - pad_y)
            cx2_p = min(w, px2)
            cy2_p = min(h, py2 + pad_y)
            p_crop = img[cy1_p:cy2_p, cx1_p:cx2_p]
            if p_crop.size == 0 or min(p_crop.shape[:2]) < 32:
                continue

            sub_res = self.coat_model.predict(
                p_crop, conf=max(0.28, coat_conf - 0.05), augment=False, device=self.device, verbose=False
            )[0]
            best_sub_coat = None
            best_sub_conf = 0.0
            for sbox in sub_res.boxes:
                sb = [int(v) for v in sbox.xyxy[0].cpu().tolist()]
                gx1, gy1 = max(0, cx1_p + sb[0]), max(0, cy1_p + sb[1])
                gx2, gy2 = min(w, cx1_p + sb[2]), min(h, cy1_p + sb[3])
                sub_bbox = [gx1, gy1, gx2, gy2]
                # Abaikan jika sub-box sebenarnya duplikat jas milik orang sebelah yang sudah WEARING
                if any(self.compute_iou(wb, sub_bbox) >= 0.35 for wb in assigned_wearing_boxes):
                    continue
                scrop = img[gy1:gy2, gx1:gx2]
                s_purple, s_pct, _ = analyze_purple_color(scrop)
                s_conf = float(sbox.conf[0])
                coat_obj = {
                    "bbox": sub_bbox,
                    "conf": s_conf,
                    "is_purple": bool(s_purple),
                    "purple_pct": float(s_pct),
                    "assigned_person": None,
                }
                coats.append(coat_obj)
                if s_conf > best_sub_conf:
                    best_sub_conf = s_conf
                    best_sub_coat = coat_obj

            if best_sub_coat is not None and self.compute_overlap(p["bbox"], best_sub_coat["bbox"]) >= 0.40:
                wear_status, wear_label = self._verify_worn_on_person(img, p["bbox"], best_sub_coat)
                p["status"] = wear_status
                p["label"] = wear_label
                p["purple_pct"] = best_sub_coat["purple_pct"]
                p["matched_coat"] = best_sub_coat
                best_sub_coat["assigned_person"] = p

        # VISUALISASI BOUNDING BOX PADA CITRA
        compliant_count = 0
        violating_count = 0
        holding_count = 0

        for p in persons:
            px1, py1, px2, py2 = p["bbox"]
            status = p["status"]

            if status == "WEARING":
                compliant_count += 1
                color = (204, 50, 153)  # Ungu/Magenta - Patuh K3
                tag = "Menggunakan Jas Lab"
            elif status == "SHOULDER_DRAPED":
                holding_count += 1
                color = (0, 165, 255)   # Oranye - Peringatan (Disangkut di Bahu)
                tag = "Tidak Menggunakan Jas Lab (Disangkut di Bahu)"
            elif status == "HOLDING_ONLY":
                holding_count += 1
                color = (0, 165, 255)   # Oranye - Peringatan (Hanya Dipegang)
                tag = "Tidak Menggunakan Jas Lab (Hanya Dipegang)"
            else:
                violating_count += 1
                color = (0, 0, 240)     # Merah - Pelanggaran K3
                tag = "Tidak Menggunakan Jas Lab"

            cv2.rectangle(annotated_img, (px1, py1), (px2, py2), color, 3)
            (lw, lh), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            cv2.rectangle(annotated_img, (px1, max(0, py1 - 28)), (px1 + lw + 8, max(28, py1)), color, -1)
            cv2.putText(annotated_img, tag, (px1 + 4, max(20, py1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

        # Cek Jas Lab ungu asli yang tergeletak tanpa ada orang (abaikan duplikat kotak jas yg dipakai)
        standalone_coats = []
        for c in coats:
            if c["assigned_person"] is None and c["is_purple"]:
                if any(self.compute_iou(wb, c["bbox"]) >= 0.25 for wb in wearing_coat_boxes):
                    continue
                cx1, cy1, cx2, cy2 = c["bbox"]
                standalone_coats.append(c)
                lbl = f"Jas Lab Tergeletak/Tidak Dipakai ({c['conf']:.0%})"
                cv2.rectangle(annotated_img, (cx1, cy1), (cx2, cy2), (120, 120, 120), 2)
                cv2.putText(annotated_img, lbl, (cx1, max(20, cy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)

        # PENENTUAN STATUS AKHIR MONITORING (PRD FR-05 & FR-06)
        if len(persons) == 0:
            if len(standalone_coats) > 0:
                overall_status = "Tidak Menggunakan Jas Lab"
                warning_message = "PERINGATAN: Jas lab terdeteksi tetapi tidak ada orang yang menggunakannya!"
            else:
                overall_status = "Area Pemantauan Kosong"
                warning_message = None
        else:
            if compliant_count == len(persons) and compliant_count > 0:
                overall_status = "Menggunakan Jas Lab"
                warning_message = None
            elif holding_count > 0 and compliant_count == 0:
                overall_status = "Tidak Menggunakan Jas Lab"
                warning_message = "PERINGATAN: Pengguna hanya memegang atau menyangkutkan jas lab di bahu dan tidak memakainya di badan!"
            else:
                overall_status = "Tidak Menggunakan Jas Lab"
                warning_message = f"PERINGATAN: Terdapat {violating_count + holding_count} orang yang Tidak Menggunakan Jas Lab di area laboratorium!"

        stats = {
            "total_persons": len(persons),
            "compliant_persons": compliant_count,
            "violating_persons": violating_count,
            "holding_persons": holding_count,
            "standalone_coats": len(standalone_coats),
        }

        return annotated_img, overall_status, warning_message, persons, coats, stats
