"""Instance-Protected Blending (Novelty 1 — Lead 2).

Prevents generative hallucination on small traffic instances (traffic sign, traffic light,
distant pedestrian/rider/bicycle) by applying full style transfer on background regions
while softly preserving high-frequency object structure inside small GT bounding boxes.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def blend_small_instances(
    sim_rgb: np.ndarray,
    stylized_rgb: np.ndarray,
    annotations: list[dict[str, Any]],
    max_small_area: float = 1024.0,
    small_instance_alpha: float = 0.35,
    protected_category_ids: tuple[int, ...] = (0, 1, 6, 7, 8, 9),
    feather_px: int = 5,
) -> np.ndarray:
    """Blend stylized image with structural detail of small GT instances.

    Protected BDD100K IDs by default:
      0: pedestrian, 1: rider, 6: motorcycle, 7: bicycle, 8: traffic light, 9: traffic sign
    """
    if sim_rgb.shape != stylized_rgb.shape:
        stylized_rgb = cv2.resize(stylized_rgb, (sim_rgb.shape[1], sim_rgb.shape[0]))

    h, w = sim_rgb.shape[:2]
    stylized_weight = np.ones((h, w), dtype=np.float32)

    for ann in annotations:
        x, y, bw, bh = ann["bbox"]
        area = bw * bh
        cid = int(ann["category_id"])
        is_small = area <= max_small_area
        is_vulnerable_medium = (cid in protected_category_ids) and (area <= max_small_area * 4.0)

        if not (is_small or is_vulnerable_medium):
            continue

        x1 = max(0, int(np.floor(x)))
        y1 = max(0, int(np.floor(y)))
        x2 = min(w, int(np.ceil(x + bw)))
        y2 = min(h, int(np.ceil(y + bh)))
        if x2 > x1 and y2 > y1:
            stylized_weight[y1:y2, x1:x2] = min(small_instance_alpha, 1.0)

    if feather_px > 0:
        ksize = feather_px * 2 + 1
        stylized_weight = cv2.GaussianBlur(stylized_weight, (ksize, ksize), 0)

    w3 = stylized_weight[..., None]
    out = w3 * stylized_rgb.astype(np.float32) + (1.0 - w3) * sim_rgb.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
