"""Shared Experiment Configuration & Manifest Utilities (Lead 1).

Provides standardized loading of `configs/experiment.yaml` and image split manifests
(`data/splits/*.txt` or `.json`) so pre-labeling and evaluation runs stay locked
and reproducible across the team.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

DEFAULT_EXPERIMENT_CONFIG: dict[str, Any] = {
    "project": {
        "name": "sim2real-style-transfer",
        "seed": 42,
        "image_long_side": 1024,
    },
    "prelabeling": {
        "detector_weights": "yolov8m.pt",
        "is_bdd10_weights": False,
        "infer_rider_heuristic": True,
        "confidence_threshold": 0.25,
        "nms_iou_threshold": 0.60,
    },
    "evaluation": {
        "retention_conf_threshold": 0.40,
        "retention_iou_thresholds": [0.50, 0.75],
        "consistency_iou_threshold": 0.50,
    },
}


def load_experiment_config(config_path: str | Path | None = "configs/experiment.yaml") -> dict[str, Any]:
    """Load experiment YAML merged over safe defaults."""
    merged: dict[str, Any] = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in DEFAULT_EXPERIMENT_CONFIG.items()
    }
    if config_path is None:
        return merged

    path = Path(config_path)
    if not path.exists():
        return merged

    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    for section, values in loaded.items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section] = {**merged[section], **values}
        else:
            merged[section] = values
    return merged


def load_manifest_entries(manifest_path: str | Path) -> set[str]:
    """Load allowed image identifiers (file_name, stem, or stringified image_id) from a split file.

    Supports:
      - Plain text `.txt` (one file_name or image_id per line, `#` comments ignored)
      - JSON `.json` (list of strings/ints, or dict with `"images"` / `"ids"` / `"file_names"`)
    """
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            raw_items = (
                data.get("file_names")
                or data.get("ids")
                or [
                    img["file_name"] if isinstance(img, dict) and "file_name" in img else img
                    for img in data.get("images", [])
                ]
            )
        else:
            raise ValueError(f"Unsupported JSON manifest structure in {path}")
        return {str(item).strip() for item in raw_items if str(item).strip()}

    entries: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            cleaned = line.split("#", 1)[0].strip()
            if cleaned:
                entries.add(cleaned)
    return entries


def filter_coco_by_manifest(
    coco_gt: dict[str, Any],
    manifest_entries: set[str],
) -> dict[str, Any]:
    """Filter a COCO GT dictionary to images matching `manifest_entries`."""
    kept_images: list[dict[str, Any]] = []
    kept_img_ids: set[int] = set()

    for img in coco_gt.get("images", []):
        img_id_str = str(img["id"])
        fname = str(img["file_name"])
        stem = Path(fname).stem
        if fname in manifest_entries or stem in manifest_entries or img_id_str in manifest_entries:
            kept_images.append(img)
            kept_img_ids.add(int(img["id"]))

    kept_anns = [
        ann for ann in coco_gt.get("annotations", []) if int(ann["image_id"]) in kept_img_ids
    ]
    return {**coco_gt, "images": kept_images, "annotations": kept_anns}
