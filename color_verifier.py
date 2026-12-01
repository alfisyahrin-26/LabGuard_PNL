import cv2
import numpy as np


def analyze_purple_color(crop_bgr):
    """
    Menganalisis proporsi warna ungu (Purple/Violet) pada area Jas Lab PNL
    menggunakan ruang warna HSV (Hue, Saturation, Value).

    Rentang Warna Ungu Khas Jas Lab PNL (Terkalibrasi):
    - Hue: 130 s/d 162 (spektrum ungu/violet murni)
    - Saturation: 70 s/d 255 (memfilter warna putih/abu-abu/biru pucat dari webcam)
    - Value: 40 s/d 240 (menghindari hitam pekat atau pantulan cahaya lampu putih ekstrim)
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return False, 0.0, None

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    # Kalibrasi warna ungu spesifik jas lab PNL
    lower_purple = np.array([130, 70, 40])
    upper_purple = np.array([162, 255, 240])

    # Masking warna ungu murni
    mask = cv2.inRange(hsv, lower_purple, upper_purple)

    total_pixels = crop_bgr.shape[0] * crop_bgr.shape[1]
    purple_pixels = cv2.countNonZero(mask)

    percentage = (purple_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

    # Ambang batas valid ditetapkan pada minimal 15%.
    is_valid = percentage >= 15.0

    return is_valid, percentage, mask
