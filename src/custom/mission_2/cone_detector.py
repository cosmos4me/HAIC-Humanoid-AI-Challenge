"""Mission 2 vision helpers: colour words, HSV cone segmentation, depth back-projection.

Pure numpy/OpenCV (no ROS), so it can be tested on saved images.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

COLORS = ("green", "blue", "orange")

COLOR_WORDS = {
    "green": ("green", "초록", "녹색", "연두"),
    "blue": ("blue", "파랑", "파란", "청색", "남색"),
    "orange": ("orange", "주황", "오렌지"),
}

# OpenCV HSV: H 0-179. Floor is yellow (H ~25-35) -> keep orange below 18.
# Tune these on the server with M2_DEBUG_DIR images.
HSV_RANGES = {
    "orange": [((0, 130, 90), (17, 255, 255)), ((172, 130, 90), (179, 255, 255))],
    "green": [((40, 90, 40), (85, 255, 255))],
    "blue": [((95, 120, 40), (130, 255, 255))],
}
MIN_AREA_PX = 120


def parse_color(text) -> Optional[str]:
    if not text:
        return None
    t = str(text).lower()
    for color, words in COLOR_WORDS.items():
        if any(w in t for w in words):
            return color
    return None


@dataclass
class ConeDetection:
    color: str
    point_cam: np.ndarray      # mean visible surface point, optical frame (x right, y down, z fwd) [m]
    area: int
    bbox: tuple                # x, y, w, h
    clipped: bool              # blob touches the image border -> centroid is biased


def color_mask(hsv: np.ndarray, color: str) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def detect_cones(rgb: np.ndarray, depth: np.ndarray, K: np.ndarray,
                 colors=COLORS, min_area: int = MIN_AREA_PX) -> dict[str, ConeDetection]:
    """Largest blob per colour -> 3D mean point from the aligned depth image."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    h_img, w_img = rgb.shape[:2]
    out: dict[str, ConeDetection] = {}
    for color in colors:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask(hsv, color), connectivity=8)
        if n <= 1:
            continue
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        vs, us = np.nonzero(labels == idx)
        z = depth[vs, us]
        ok = np.isfinite(z) & (z > 0.2) & (z < 10.0)
        if ok.sum() < 20:
            continue
        ok &= np.abs(z - np.median(z[ok])) < 0.5          # drop background leaking into the mask
        us, vs, z = us[ok], vs[ok], z[ok]
        pts = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1)
        x, y, w, h = (int(v) for v in stats[idx, :4])
        clipped = y + h >= h_img - 2 or x <= 1 or x + w >= w_img - 2
        out[color] = ConeDetection(color, pts.mean(axis=0), area, (x, y, w, h), clipped)
    return out


def draw_debug(rgb: np.ndarray, dets: dict[str, ConeDetection], target: str) -> np.ndarray:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for c, d in dets.items():
        x, y, w, h = d.bbox
        col = (0, 0, 255) if c == target else (255, 255, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.putText(img, f"{c} z={d.point_cam[2]:.2f}{' clip' if d.clipped else ''}",
                    (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return img
