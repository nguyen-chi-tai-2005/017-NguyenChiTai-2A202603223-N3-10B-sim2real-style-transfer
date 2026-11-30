"""Unified 11-class taxonomy and rider+vehicle merging logic (TV3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

UNIFIED_CLASSES: dict[int, str] = {
    0: "Car",
    1: "Bus",
    2: "Truck",
    3: "Other vehicle",
    4: "Motorcycle",
    5: "Motorcyclist",
    6: "Bicycle",
    7: "Cyclist",
    8: "Pedestrian",
    9: "Sign",
    10: "Traffic light",
}


def load_taxonomy_config(config_path: str | Path = "configs/taxonomy_11classes.yaml") -> dict[str, Any]:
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


def union_bbox_xywh(box_a: list[float], box_b: list[float]) -> list[float]:
    ax1, ay1, ax2, ay2 = bbox_xywh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = bbox_xywh_to_xyxy(box_b)
    ux1, uy1 = min(ax1, bx1), min(ay1, by1)
    ux2, uy2 = max(ax2, bx2), max(ay2, by2)
    return [ux1, uy1, ux2 - ux1, uy2 - uy1]


def passes_min_size_rule(
    bbox_xywh: list[float],
    img_width: int,
    img_height: int,
    min_short_side_ratio: float = 0.0125,
) -> bool:
    """Enforce labeling_guideline.md Rule 2.3: short bbox side >= 1.25% of image long side."""
    _, _, w, h = bbox_xywh
    short_side = min(w, h)
    long_img_side = max(img_width, img_height)
    return short_side >= (min_short_side_ratio * long_img_side)


def merge_riders_with_two_wheelers(
    raw_objects: list[dict[str, Any]],
    dataset_name: str,
    taxonomy_cfg: dict[str, Any],
    pair_iou_threshold: float = 0.05,
) -> list[dict[str, Any]]:
    """Map native SHIFT/BDD100K/VKITTI2 labels to 11 classes and merge Rider + 2-Wheeler.

    Per labeling_guideline.md:
      - Motorcycle with >=1 rider -> single instance 'Motorcyclist' (5)
      - Bicycle with >=1 rider -> single instance 'Cyclist' (7)
      - Unpaired rider -> fallback to 'Pedestrian' (8) if standing, or 'Motorcyclist' if labeled motorcyclist
    """
    ds_key = dataset_name.lower()
    mapping: dict[str, Any] = taxonomy_cfg["dataset_mappings"][ds_key]
    rider_names = {n.lower() for n in mapping.get("rider_class_names", [])}
    norm_map = {k.lower(): v for k, v in mapping.items() if k != "rider_class_names"}

    riders: list[dict[str, Any]] = []
    two_wheelers: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []

    for obj in raw_objects:
        raw_cls = str(obj["category"]).strip()
        cls_lookup = raw_cls if ds_key == "vkitti2" else raw_cls.lower()

        if raw_cls.lower() in rider_names:
            riders.append(obj)
            continue

        mapped_id = mapping.get(cls_lookup) if ds_key == "vkitti2" else norm_map.get(cls_lookup)
        if mapped_id is None:
            continue

        entry = {**obj, "category_id": int(mapped_id)}
        if mapped_id in (4, 6):
            two_wheelers.append(entry)
        else:
            others.append(entry)

    # Greedily pair each rider to the highest-IoU overlapping motorcycle (4) or bicycle (6)
    for rider in riders:
        best_idx = -1
        best_iou = 0.0
        for idx, vehicle in enumerate(two_wheelers):
            iou = compute_box_iou_xywh(rider["bbox"], vehicle["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx >= 0 and best_iou >= pair_iou_threshold:
            target = two_wheelers[best_idx]
            target["bbox"] = union_bbox_xywh(target["bbox"], rider["bbox"])
            if target["category_id"] == 4:
                target["category_id"] = 5  # Motorcycle -> Motorcyclist
            elif target["category_id"] == 6:
                target["category_id"] = 7  # Bicycle -> Cyclist
        else:
            r_name = str(rider["category"]).lower()
            fallback_id = 5 if "motor" in r_name else (7 if "bicyc" in r_name else 8)
            others.append({**rider, "category_id": fallback_id})

    return others + two_wheelers
