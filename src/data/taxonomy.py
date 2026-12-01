"""Standard BDD100K 10-class taxonomy and cross-dataset mapping utilities (TV3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Official BDD100K 10 Object Detection Classes (aligned natively with SHIFT)
UNIFIED_CLASSES: dict[int, str] = {
    0: "pedestrian",
    1: "rider",
    2: "car",
    3: "truck",
    4: "bus",
    5: "train",
    6: "motorcycle",
    7: "bicycle",
    8: "traffic light",
    9: "traffic sign",
}


def load_taxonomy_config(config_path: str | Path = "configs/taxonomy_bdd100k.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def bbox_xywh_to_xyxy(bbox: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    return x, y, x + w, y + h


def compute_box_iou_xywh(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = bbox_xywh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = bbox_xywh_to_xyxy(box_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0.0 else 0.0


def passes_min_size_rule(bbox_xywh: list[float], min_side_px: float = 4.0) -> bool:
    """Filter degenerate 1-2px rendering artifacts while keeping valid small objects."""
    _, _, w, h = bbox_xywh
    return min(w, h) >= min_side_px


def map_raw_objects_to_bdd100k(
    raw_objects: list[dict[str, Any]],
    dataset_name: str,
    taxonomy_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Map native SHIFT, BDD100K, or Virtual KITTI 2 labels to BDD100K 10-class IDs."""
    ds_key = dataset_name.lower()
    mapping: dict[str, int] = taxonomy_cfg["dataset_mappings"][ds_key]
    norm_map = {k.lower(): int(v) for k, v in mapping.items()}

    mapped_objects: list[dict[str, Any]] = []
    for obj in raw_objects:
        raw_cls = str(obj["category"]).strip()
        mapped_id = mapping.get(raw_cls) if ds_key == "vkitti2" else norm_map.get(raw_cls.lower())
        if mapped_id is None:
            continue
        mapped_objects.append({**obj, "category_id": int(mapped_id)})

    return mapped_objects
