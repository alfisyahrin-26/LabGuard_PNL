"""
Dataset Duplication (24x = ~1,392 Images), CCTV-Targeted Augmentation & Fine-Tuning
LabGuard PNL - High-Recall Generalization for Real-World & CCTV Hallway Monitoring

Preserves original train/, valid/, and test/ folders untouched.
Generates ~1,392 duplicated & augmented images from the 58 originals specifically targeting:
- Open / unbuttoned lab coats showing inner shirts + backpack straps
- High-angle CCTV perspective warp (overhead downward angle)
- Overlapping crowd composites (multiple people standing/walking closely)
- Lower-body / desk occlusion & close-up webcam crops
- Far-distance / hallway small-scale views
- Bright corridor glare, cool fluorescent, dark shadow, motion blur, & camera tilt
"""

import os
import shutil
import random
import tempfile
from pathlib import Path

os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import cv2
import numpy as np
import torch
from ultralytics import YOLO

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def read_yolo_labels(label_path: Path):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append((cls_id, cx, cy, w, h))
    return boxes


def write_yolo_labels(label_path: Path, boxes):
    lines = []
    for cls_id, cx, cy, w, h in boxes:
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        if w >= 0.025 and h >= 0.025:
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    label_path.write_text("\n".join(lines), encoding="utf-8")
    return len(lines) > 0


def yolo_to_xyxy(boxes, img_w, img_h):
    out = []
    for cls_id, cx, cy, w, h in boxes:
        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h
        out.append([cls_id, x1, y1, x2, y2])
    return out


def xyxy_to_yolo(xyxy_boxes, img_w, img_h):
    out = []
    for cls_id, x1, y1, x2, y2 in xyxy_boxes:
        x1 = max(0.0, min(float(img_w), x1))
        y1 = max(0.0, min(float(img_h), y1))
        x2 = max(0.0, min(float(img_w), x2))
        y2 = max(0.0, min(float(img_h), y2))
        bw = x2 - x1
        bh = y2 - y1
        if bw > 6 and bh > 6:
            cx = (x1 + x2) / 2.0 / img_w
            cy = (y1 + y2) / 2.0 / img_h
            out.append((cls_id, cx, cy, bw / img_w, bh / img_h))
    return out


def aug_hflip(img, boxes):
    return cv2.flip(img, 1), [(c, 1.0 - cx, cy, w, h) for c, cx, cy, w, h in boxes]


def aug_open_coat_backpack(img, boxes, add_backpack=True):
    """
    Simulates unbuttoned/open lab coat revealing inner shirt (white/black/gray/plaid)
    down the middle + optional backpack straps over shoulders (crucial for campus CCTV!).
    """
    h_img, w_img = img.shape[:2]
    out_img = img.copy()
    xyxy = yolo_to_xyxy(boxes, w_img, h_img)

    shirt_palettes = [
        (238, 238, 238),  # white shirt
        (32, 32, 36),     # black t-shirt
        (170, 175, 180),  # light gray
        (45, 55, 75),     # dark navy/plaid tone
    ]
    shirt_col = random.choice(shirt_palettes)

    for _, x1, y1, x2, y2 in xyxy:
        bw = max(10.0, x2 - x1)
        bh = max(10.0, y2 - y1)
        # Inner shirt vertical opening in the center ~18%-30% width
        open_w = bw * random.uniform(0.18, 0.30)
        cx = (x1 + x2) / 2.0 + random.uniform(-0.05, 0.05) * bw
        sx1 = int(max(0, cx - open_w / 2.0))
        sx2 = int(min(w_img, cx + open_w / 2.0))
        sy1 = int(max(0, y1 + bh * 0.04))
        sy2 = int(min(h_img, y2 - bh * 0.04))
        cv2.rectangle(out_img, (sx1, sy1), (sx2, sy2), shirt_col, -1)

        # Optional subtle collar V-lines or plaid stripes
        if random.random() < 0.45:
            for py in range(sy1, sy2, 12):
                cv2.line(out_img, (sx1, py), (sx2, py), (max(0, shirt_col[0] - 25), max(0, shirt_col[1] - 25), max(0, shirt_col[2] - 25)), 1)

        # Backpack straps over left/right shoulders
        if add_backpack:
            strap_col = random.choice([(28, 28, 32), (80, 82, 88), (45, 40, 40)])
            strap_w = max(5, int(bw * random.uniform(0.07, 0.11)))
            lx = int(x1 + bw * random.uniform(0.16, 0.24))
            rx = int(x2 - bw * random.uniform(0.16, 0.24))
            ty_end = int(y1 + bh * random.uniform(0.55, 0.78))
            cv2.line(out_img, (lx, int(y1)), (lx + int(bw * 0.04), ty_end), strap_col, strap_w)
            cv2.line(out_img, (rx, int(y1)), (rx - int(bw * 0.04), ty_end), strap_col, strap_w)

    if random.random() < 0.5:
        out_img, boxes = aug_hflip(out_img, boxes)
    return out_img, boxes


def aug_cctv_perspective(img, boxes):
    """
    Simulates overhead high-angle CCTV camera tilt using 3D perspective warp
    (shoulders wider, lower body slightly compressed downward + vertical angle).
    """
    h_img, w_img = img.shape[:2]
    src_pts = np.float32([[0, 0], [w_img, 0], [0, h_img], [w_img, h_img]])

    top_inset = random.uniform(0.0, 0.06) * w_img
    bot_inset = random.uniform(0.12, 0.22) * w_img
    shear_x = random.uniform(-0.08, 0.08) * w_img
    dst_pts = np.float32([
        [top_inset, 0],
        [w_img - top_inset, 0],
        [bot_inset + shear_x, h_img],
        [w_img - bot_inset + shear_x, h_img],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(img, M, (w_img, h_img), borderMode=cv2.BORDER_REFLECT_101)

    xyxy = yolo_to_xyxy(boxes, w_img, h_img)
    new_xyxy = []
    for cls_id, x1, y1, x2, y2 in xyxy:
        pts = np.float32([[[x1, y1], [x2, y1], [x1, y2], [x2, y2]]])
        trans = cv2.perspectiveTransform(pts, M)[0]
        new_xyxy.append([
            cls_id,
            float(trans[:, 0].min()),
            float(trans[:, 1].min()),
            float(trans[:, 0].max()),
            float(trans[:, 1].max()),
        ])
    return warped, xyxy_to_yolo(new_xyxy, w_img, h_img)


def aug_aspect_walking(img, boxes):
    """Simulate narrow side/walking pose silhouette commonly seen in hallway CCTV."""
    h_img, w_img = img.shape[:2]
    squeeze_x = random.uniform(0.60, 0.78)
    nw = int(w_img * squeeze_x)
    squeezed = cv2.resize(img, (nw, h_img), interpolation=cv2.INTER_AREA)

    bg_val = random.randint(155, 215)
    canvas = np.full((h_img, w_img, 3), (bg_val, bg_val, bg_val - 4), dtype=np.uint8)
    ox = random.randint(0, w_img - nw)
    canvas[:, ox:ox + nw] = squeezed

    xyxy = yolo_to_xyxy(boxes, w_img, h_img)
    new_xyxy = [[c, x1 * squeeze_x + ox, y1, x2 * squeeze_x + ox, y2] for c, x1, y1, x2, y2 in xyxy]
    if random.random() < 0.5:
        return aug_hflip(canvas, xyxy_to_yolo(new_xyxy, w_img, h_img))
    return canvas, xyxy_to_yolo(new_xyxy, w_img, h_img)


def aug_lower_occlusion(img, boxes):
    h_img, w_img = img.shape[:2]
    out_img = img.copy()
    xyxy = yolo_to_xyxy(boxes, w_img, h_img)
    new_xyxy = []
    desk_color = (random.randint(140, 220), random.randint(145, 220), random.randint(140, 215))
    for cls_id, x1, y1, x2, y2 in xyxy:
        bh = y2 - y1
        cut_y = int(max(y1 + 18, min(h_img - 5, y1 + bh * random.uniform(0.42, 0.65))))
        cv2.rectangle(out_img, (0, cut_y), (w_img, h_img), desk_color, -1)
        cv2.line(out_img, (0, cut_y), (w_img, cut_y), (85, 85, 85), 2)
        new_xyxy.append([cls_id, x1, y1, x2, float(cut_y)])
    return out_img, xyxy_to_yolo(new_xyxy, w_img, h_img)


def aug_closeup_crop(img, boxes):
    h_img, w_img = img.shape[:2]
    xyxy = yolo_to_xyxy(boxes, w_img, h_img)
    if not xyxy:
        return img, boxes
    _, x1, y1, x2, y2 = xyxy[0]
    cx = (x1 + x2) / 2.0
    crop_w = w_img * random.uniform(0.52, 0.72)
    crop_h = h_img * random.uniform(0.52, 0.72)
    rx1 = int(max(0, min(w_img - crop_w, cx - crop_w * random.uniform(0.42, 0.58))))
    ry1 = int(max(0, min(h_img - crop_h, y1 - crop_h * random.uniform(0.16, 0.34))))
    rx2, ry2 = int(min(w_img, rx1 + crop_w)), int(min(h_img, ry1 + crop_h))

    cropped = img[ry1:ry2, rx1:rx2]
    ch, cw = cropped.shape[:2]
    resized = cv2.resize(cropped, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
    sx, sy = w_img / max(1, cw), h_img / max(1, ch)

    new_xyxy = []
    for cls_id, bx1, by1, bx2, by2 in xyxy:
        ix1, iy1 = max(0.0, (bx1 - rx1) * sx), max(0.0, (by1 - ry1) * sy)
        ix2, iy2 = min(float(w_img), (bx2 - rx1) * sx), min(float(h_img), (by2 - ry1) * sy)
        if (ix2 - ix1) > 25 and (iy2 - iy1) > 25:
            new_xyxy.append([cls_id, ix1, iy1, ix2, iy2])
    return resized, xyxy_to_yolo(new_xyxy, w_img, h_img)


def aug_zoom_out(img, boxes, scale_range=(0.35, 0.62)):
    h_img, w_img = img.shape[:2]
    scale = random.uniform(*scale_range)
    nw, nh = int(w_img * scale), int(h_img * scale)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    bg_val = random.randint(120, 215)
    canvas = np.full((h_img, w_img, 3), (bg_val, bg_val + 2, bg_val - 4), dtype=np.uint8)
    ox = random.randint(0, w_img - nw)
    oy = random.randint(0, h_img - nh)
    canvas[oy:oy + nh, ox:ox + nw] = small

    xyxy = yolo_to_xyxy(boxes, w_img, h_img)
    new_xyxy = [[c, x1 * scale + ox, y1 * scale + oy, x2 * scale + ox, y2 * scale + oy] for c, x1, y1, x2, y2 in xyxy]
    return canvas, xyxy_to_yolo(new_xyxy, w_img, h_img)


def aug_lighting(img, boxes, bright=True):
    if bright:
        alpha, beta = random.uniform(1.12, 1.38), random.randint(18, 42)
    else:
        alpha, beta = random.uniform(0.58, 0.82), random.randint(-35, -10)
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if random.random() < 0.5:
        out, boxes = aug_hflip(out, boxes)
    return out, boxes


def aug_rotate_tilt(img, boxes):
    h_img, w_img = img.shape[:2]
    angle = random.choice([-1, 1]) * random.uniform(10.0, 18.0)
    M = cv2.getRotationMatrix2D((w_img / 2.0, h_img / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w_img, h_img), borderMode=cv2.BORDER_REFLECT_101)

    xyxy = yolo_to_xyxy(boxes, w_img, h_img)
    new_xyxy = []
    for cls_id, x1, y1, x2, y2 in xyxy:
        corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x1, y2, 1.0], [x2, y2, 1.0]])
        trans = corners @ M.T
        nx1, ny1, nx2, ny2 = trans[:, 0].min(), trans[:, 1].min(), trans[:, 0].max(), trans[:, 1].max()
        bw, bh = nx2 - nx1, ny2 - ny1
        new_xyxy.append([cls_id, nx1 + bw * 0.06, ny1 + bh * 0.06, nx2 - bw * 0.06, ny2 - bh * 0.06])
    return rotated, xyxy_to_yolo(new_xyxy, w_img, h_img)


def aug_webcam_blur(img, boxes):
    # Motion-like directional or Gaussian blur + mild JPEG/noise artifact
    if random.random() < 0.5:
        k = random.choice([5, 7])
        kernel = np.zeros((k, k))
        kernel[k // 2, :] = np.ones(k) / k
        blurred = cv2.filter2D(img, -1, kernel)
    else:
        k = random.choice([3, 5])
        blurred = cv2.GaussianBlur(img, (k, k), 0)
    noise = np.random.normal(0, 7, blurred.shape).astype(np.int16)
    noisy = np.clip(blurred.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        noisy, boxes = aug_hflip(noisy, boxes)
    return noisy, boxes


def aug_multiperson_grid(samples, canvas_size=640, grid_type="2x2"):
    canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    all_xyxy = []
    if grid_type == "2x1":
        cell_w, cell_h = canvas_size // 2, canvas_size
        placements = [(0, 0), (cell_w, 0)]
    elif grid_type == "3x1":
        cell_w, cell_h = canvas_size // 3, canvas_size
        placements = [(0, 0), (cell_w, 0), (cell_w * 2, 0)]
    else:
        cell_w, cell_h = canvas_size // 2, canvas_size // 2
        placements = [(0, 0), (cell_w, 0), (0, cell_h), (cell_w, cell_h)]

    for (ox, oy), (img, boxes) in zip(placements, samples):
        r = random.random()
        if r < 0.35:
            img, boxes = aug_open_coat_backpack(img, boxes, add_backpack=True)
        elif r < 0.65:
            img, boxes = aug_lower_occlusion(img, boxes)
        elif r < 0.85:
            img, boxes = aug_hflip(img, boxes)

        ih, iw = img.shape[:2]
        resized = cv2.resize(img, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        canvas[oy:oy + cell_h, ox:ox + cell_w] = resized

        sx, sy = cell_w / iw, cell_h / ih
        for cls_id, x1, y1, x2, y2 in yolo_to_xyxy(boxes, iw, ih):
            all_xyxy.append([cls_id, x1 * sx + ox, y1 * sy + oy, x2 * sx + ox, y2 * sy + oy])

    return canvas, xyxy_to_yolo(all_xyxy, canvas_size, canvas_size)


def aug_crowded_hallway(samples, canvas_size=640):
    """
    Creates crowded overlapping multi-person hallway scenes (background + midground + foreground)
    with open coats / backpacks / scale depth differences!
    """
    bg_val = random.randint(175, 225)
    canvas = np.full((canvas_size, canvas_size, 3), (bg_val, bg_val, bg_val), dtype=np.uint8)
    # Draw subtle corridor floor/wall perspective lines
    cv2.rectangle(canvas, (0, int(canvas_size * 0.65)), (canvas_size, canvas_size), (bg_val - 35, bg_val - 35, bg_val - 30), -1)

    all_xyxy = []
    # 3 people at increasing depth scales: far (0.35), mid (0.55), near (0.78)
    configs = [
        (random.uniform(0.32, 0.42), random.randint(40, 260), random.randint(20, 120)),
        (random.uniform(0.48, 0.60), random.randint(150, 340), random.randint(100, 220)),
        (random.uniform(0.65, 0.82), random.randint(10, 220), random.randint(180, 260)),
    ]

    for (img, boxes), (sc, ox, oy) in zip(samples, configs):
        if random.random() < 0.6:
            img, boxes = aug_open_coat_backpack(img, boxes, add_backpack=True)
        elif random.random() < 0.5:
            img, boxes = aug_hflip(img, boxes)

        ih, iw = img.shape[:2]
        nw, nh = int(iw * sc), int(ih * sc)
        # Paste tightly around subject region so backgrounds don't wipe out everything behind
        xyxy = yolo_to_xyxy(boxes, iw, ih)
        if not xyxy:
            continue
        _, bx1, by1, bx2, by2 = xyxy[0]
        # Crop slightly wider than coat to include shoulders/head
        sub_x1 = max(0, int(bx1 - 0.25 * (bx2 - bx1)))
        sub_x2 = min(iw, int(bx2 + 0.25 * (bx2 - bx1)))
        sub_y1 = max(0, int(by1 - 0.35 * (by2 - by1)))
        sub_y2 = min(ih, int(by2 + 0.15 * (by2 - by1)))
        sub = img[sub_y1:sub_y2, sub_x1:sub_x2]
        sh, sw = sub.shape[:2]
        if sw < 10 or sh < 10:
            continue

        dw, dh = max(20, int(sw * sc)), max(20, int(sh * sc))
        sub_r = cv2.resize(sub, (dw, dh), interpolation=cv2.INTER_AREA)

        ox = max(0, min(canvas_size - dw, ox))
        oy = max(0, min(canvas_size - dh, oy))
        canvas[oy:oy + dh, ox:ox + dw] = sub_r

        # Update any existing overlapping boxes slightly? Keep foreground box exact, filter severely occluded background boxes
        nx1 = (bx1 - sub_x1) * sc + ox
        ny1 = (by1 - sub_y1) * sc + oy
        nx2 = (bx2 - sub_x1) * sc + ox
        ny2 = (by2 - sub_y1) * sc + oy
        all_xyxy.append([0, nx1, ny1, nx2, ny2])

    return canvas, xyxy_to_yolo(all_xyxy, canvas_size, canvas_size)


def build_augmented_dataset(project_root: Path):
    src_img_dir = project_root / "train" / "images"
    src_lbl_dir = project_root / "train" / "labels"

    aug_root = project_root / "train_augmented"
    if aug_root.exists():
        shutil.rmtree(aug_root)
    dst_img_dir = aug_root / "images"
    dst_lbl_dir = aug_root / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    orig_pairs = []
    for img_path in sorted(src_img_dir.glob("*.*")):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        boxes = read_yolo_labels(lbl_path)
        if img is not None and boxes:
            orig_pairs.append((img_path.stem, img, boxes))

    print(f"[Dataset] Ditemukan {len(orig_pairs)} pasangan citra & label training asli.")
    total_saved = 0

    def save_sample(name, image, boxes):
        nonlocal total_saved
        if not boxes:
            return
        lbl_ok = write_yolo_labels(dst_lbl_dir / f"{name}.txt", boxes)
        if lbl_ok:
            cv2.imwrite(str(dst_img_dir / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            total_saved += 1
        else:
            (dst_lbl_dir / f"{name}.txt").unlink(missing_ok=True)

    # 16 per-image variations (58 x 16 = 928 images)
    for idx, (stem, img, boxes) in enumerate(orig_pairs):
        short = stem[:16]
        save_sample(f"{idx:03d}_01_orig_{short}", img, boxes)
        save_sample(f"{idx:03d}_02_hflip_{short}", *aug_hflip(img, boxes))
        save_sample(f"{idx:03d}_03_opencoat_bp1_{short}", *aug_open_coat_backpack(img, boxes, add_backpack=True))
        save_sample(f"{idx:03d}_04_opencoat_bp2_{short}", *aug_open_coat_backpack(img, boxes, add_backpack=True))
        save_sample(f"{idx:03d}_05_opencoat_nobp_{short}", *aug_open_coat_backpack(img, boxes, add_backpack=False))
        save_sample(f"{idx:03d}_06_cctv_persp1_{short}", *aug_cctv_perspective(img, boxes))
        # Combine perspective + open coat for realistic CCTV hallway!
        op_im, op_bx = aug_open_coat_backpack(img, boxes, add_backpack=True)
        save_sample(f"{idx:03d}_07_cctv_open_{short}", *aug_cctv_perspective(op_im, op_bx))
        save_sample(f"{idx:03d}_08_walk_side_{short}", *aug_aspect_walking(img, boxes))
        save_sample(f"{idx:03d}_09_occ_desk_{short}", *aug_lower_occlusion(img, boxes))
        save_sample(f"{idx:03d}_10_crop_close_{short}", *aug_closeup_crop(img, boxes))
        save_sample(f"{idx:03d}_11_zoomout_far_{short}", *aug_zoom_out(img, boxes, (0.34, 0.55)))
        save_sample(f"{idx:03d}_12_zoomout_mid_{short}", *aug_zoom_out(op_im, op_bx, (0.48, 0.68)))
        save_sample(f"{idx:03d}_13_bright_corridor_{short}", *aug_lighting(img, boxes, bright=True))
        save_sample(f"{idx:03d}_14_dark_shadow_{short}", *aug_lighting(img, boxes, bright=False))
        save_sample(f"{idx:03d}_15_tilt_{short}", *aug_rotate_tilt(img, boxes))
        save_sample(f"{idx:03d}_16_motion_blur_{short}", *aug_webcam_blur(img, boxes))

    # Multi-person & crowded hallway composites (8 x 58 = 464 images -> Total ~1,392 images = 24x!)
    for k in range(len(orig_pairs)):
        s2 = random.sample(orig_pairs, 2)
        save_sample(f"multi2x1_a_{k:03d}", *aug_multiperson_grid([(s[1], s[2]) for s in s2], 640, "2x1"))
        s2b = random.sample(orig_pairs, 2)
        save_sample(f"multi2x1_b_{k:03d}", *aug_multiperson_grid([(s[1], s[2]) for s in s2b], 640, "2x1"))

        s3 = random.sample(orig_pairs, 3)
        save_sample(f"multi3x1_{k:03d}", *aug_multiperson_grid([(s[1], s[2]) for s in s3], 640, "3x1"))

        s4 = random.sample(orig_pairs, 4)
        save_sample(f"multi2x2_a_{k:03d}", *aug_multiperson_grid([(s[1], s[2]) for s in s4], 640, "2x2"))
        s4b = random.sample(orig_pairs, 4)
        save_sample(f"multi2x2_b_{k:03d}", *aug_multiperson_grid([(s[1], s[2]) for s in s4b], 640, "2x2"))

        # Crowded hallway overlapping depth composites (3x per image = 174 images)
        for c_idx in range(3):
            sc3 = random.sample(orig_pairs, 3)
            save_sample(f"crowd_{c_idx}_{k:03d}", *aug_crowded_hallway([(s[1], s[2]) for s in sc3], 640))

    data_aug_yaml = project_root / "data_augmented.yaml"
    yaml_content = (
        f"path: {project_root.as_posix()}\n"
        f"train: train_augmented/images\n"
        f"val: valid/images\n"
        f"test: test/images\n\n"
        f"nc: 1\n"
        f"names: ['Lab-Coat']\n"
    )
    data_aug_yaml.write_text(yaml_content, encoding="utf-8")

    print(f"[Augmentation] Total dataset training hasil duplikasi 24x & augmentasi: {total_saved} citra.")
    print(f"[Config] Disimpan ke: {data_aug_yaml}")
    return data_aug_yaml, total_saved


def main():
    project_root = Path(__file__).resolve().parent
    print("=" * 72)
    print(" LabGuard PNL - 24x Dataset Duplication, CCTV Augmentation & Fine-Tuning")
    print("=" * 72)

    data_aug_yaml, total_train = build_augmented_dataset(project_root)

    # Start from pretrained yolov8n.pt OR fine-tune v1; using best.pt with higher LR (0.005)
    # unlearns rigid front-only coat bias while keeping core purple coat features
    v1_backup = project_root / "runs" / "detect" / "train_v1_backup" / "weights" / "best.pt"
    cur_best = project_root / "runs" / "detect" / "train" / "weights" / "best.pt"
    base_weights = cur_best if cur_best.exists() else (v1_backup if v1_backup.exists() else project_root / "yolov8n.pt")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"\n[Fine-Tuning] Bobot awal: {base_weights}")
    print(f"[Hardware] Device: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    model = YOLO(str(base_weights))
    model.train(
        data=str(data_aug_yaml),
        epochs=100,
        patience=25,
        batch=16,
        imgsz=640,
        device=device,
        workers=2,
        optimizer="SGD",
        lr0=0.0045,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        hsv_h=0.018,
        hsv_s=0.55,
        hsv_v=0.45,
        degrees=14.0,
        translate=0.18,
        scale=0.65,
        shear=6.0,
        perspective=0.0006,
        fliplr=0.5,
        mosaic=0.9,
        mixup=0.20,
        erasing=0.35,
        close_mosaic=15,
        project=str(project_root / "runs" / "detect"),
        name="train_finetuned_v2",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    finetuned_best = project_root / "runs" / "detect" / "train_finetuned_v2" / "weights" / "best.pt"
    print(f"\n[Fine-Tuning Selesai] Bobot baru: {finetuned_best}")

    ft_model = YOLO(str(finetuned_best))
    print("\n--- Evaluasi Validation Set Asli (17 gambar) ---")
    val_m = ft_model.val(data=str(data_aug_yaml), split="val", imgsz=640, device=device, verbose=False)
    print(f"  Val Precision: {val_m.box.mp*100:.2f}% | Recall: {val_m.box.mr*100:.2f}% | mAP@50: {val_m.box.map50*100:.2f}% | mAP@50-95: {val_m.box.map*100:.2f}%")

    print("\n--- Evaluasi Testing Set Asli (8 gambar) ---")
    test_m = ft_model.val(data=str(data_aug_yaml), split="test", imgsz=640, device=device, verbose=False)
    print(f"  Test Precision: {test_m.box.mp*100:.2f}% | Recall: {test_m.box.mr*100:.2f}% | mAP@50: {test_m.box.map50*100:.2f}% | mAP@50-95: {test_m.box.map*100:.2f}%")


if __name__ == "__main__":
    main()
