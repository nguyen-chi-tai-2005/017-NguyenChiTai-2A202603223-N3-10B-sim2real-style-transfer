"""Dataset converter for BDD100K / SHIFT / Virtual KITTI 2 -> Unified 11-Class COCO JSON (TV3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.taxonomy import (
    UNIFIED_CLASSES,
    load_taxonomy_config,
    merge_riders_with_two_wheelers,
    passes_min_size_rule,
)


def build_coco_categories() -> list[dict[str, Any]]:
    return [
        {"id": cid, "name": cname, "supercategory": "traffic"}
        for cid, cname in UNIFIED_CLASSES.items()
    ]


def convert_bdd100k_or_shift_frames(
    frames_json_path: str | Path,
    output_coco_path: str | Path,
    dataset_name: str = "shift",
    taxonomy_path: str | Path = "configs/taxonomy_11classes.yaml",
    default_width: int = 1280,
    default_height: int = 720,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Convert BDD100K / SHIFT Scalabel-format JSON into standardized 11-class COCO JSON."""
    taxonomy_cfg = load_taxonomy_config(taxonomy_path)
    min_ratio = float(taxonomy_cfg["filtering"]["min_short_side_ratio"])

    with open(frames_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    frames = payload["frames"] if isinstance(payload, dict) and "frames" in payload else payload
    if max_images is not None:
        frames = frames[:max_images]

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, frame in enumerate(frames, start=1):
        file_name = frame.get("name") or frame.get("file_name")
        width = int(frame.get("width", default_width))
        height = int(frame.get("height", default_height))
        attrs = frame.get("attributes", {})

        images.append(
            {
                "id": img_id,
                "file_name": file_name,
                "width": width,
                "height": height,
                "weather": attrs.get("weather", "unknown"),
                "timeofday": attrs.get("timeofday", "unknown"),
            }
        )

        raw_objs: list[dict[str, Any]] = []
        for lbl in frame.get("labels", []) or []:
            box2d = lbl.get("box2d")
            if not box2d:
                continue
            x1, y1, x2, y2 = (
                float(box2d["x1"]),
                float(box2d["y1"]),
                float(box2d["x2"]),
                float(box2d["y2"]),
            )
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            raw_objs.append({"category": lbl["category"], "bbox": [x1, y1, w, h]})

        merged = merge_riders_with_two_wheelers(raw_objs, dataset_name, taxonomy_cfg)
        for obj in merged:
            bbox = obj["bbox"]
            if not passes_min_size_rule(bbox, width, height, min_ratio):
                continue
            area = bbox[2] * bbox[3]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": obj["category_id"],
                    "bbox": [round(v, 2) for v in bbox],
                    "area": round(area, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_dict = {
        "info": {"description": f"{dataset_name.upper()} standardized to 11 classes"},
        "categories": build_coco_categories(),
        "images": images,
        "annotations": annotations,
    }

    output_coco_path = Path(output_coco_path)
    output_coco_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_coco_path, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f, indent=2, ensure_ascii=False)

    return coco_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SHIFT / BDD100K annotations to 11-class COCO JSON.")
    parser.add_argument("--input", required=True, help="Path to SHIFT or BDD100K JSON annotations.")
    parser.add_argument("--output", required=True, help="Output COCO JSON path.")
    parser.add_argument("--dataset", choices=["shift", "bdd100k"], default="shift")
    parser.add_argument("--max-images", type=int, default=None, help="Optional subset size limit.")
    args = parser.parse_args()

    coco = convert_bdd100k_or_shift_frames(
        frames_json_path=args.input,
        output_coco_path=args.output,
        dataset_name=args.dataset,
        max_images=args.max_images,
    )
    print(f"Saved {len(coco['images'])} images and {len(coco['annotations'])} instances -> {args.output}")


if __name__ == "__main__":
    main()
