"""Virtual KITTI 2 (bbox.txt + info.txt) -> Standard BDD100K 10-Class COCO JSON converter (TV3)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image

from src.data.prepare_datasets import build_coco_categories
from src.data.taxonomy import load_taxonomy_config, passes_min_size_rule


def convert_vkitti2_sequence(
    vkitti_rgb_dir: str | Path,
    bbox_txt_path: str | Path,
    info_txt_path: str | Path,
    output_coco_path: str | Path,
    camera_id: int = 0,
    taxonomy_path: str | Path = "configs/taxonomy_bdd100k.yaml",
) -> dict[str, Any]:
    """Convert a Virtual KITTI 2 sequence (e.g., Scene01/clone) into BDD100K-aligned COCO JSON."""
    taxonomy_cfg = load_taxonomy_config(taxonomy_path)
    vkitti_map: dict[str, int] = taxonomy_cfg["dataset_mappings"]["vkitti2"]
    min_side_px = float(taxonomy_cfg["filtering"].get("min_box_side_px", 4.0))

    track_to_label: dict[int, str] = {}
    with open(info_txt_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=" ")
        for row in reader:
            track_to_label[int(row["trackID"])] = row["label"]

    rgb_dir = Path(vkitti_rgb_dir)
    frame_boxes: dict[int, list[dict[str, Any]]] = {}
    with open(bbox_txt_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=" ")
        for row in reader:
            if int(row["cameraID"]) != camera_id:
                continue
            frame_idx = int(row["frame"])
            track_id = int(row["trackID"])
            raw_cls = track_to_label.get(track_id)
            if raw_cls is None or raw_cls not in vkitti_map:
                continue

            left, right = float(row["left"]), float(row["right"])
            top, bottom = float(row["top"]), float(row["bottom"])
            w, h = max(0.0, right - left), max(0.0, bottom - top)
            if w <= 0 or h <= 0:
                continue
            frame_boxes.setdefault(frame_idx, []).append(
                {"category_id": int(vkitti_map[raw_cls]), "bbox": [left, top, w, h]}
            )

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, img_path in enumerate(sorted(rgb_dir.glob("rgb_*.jpg")), start=1):
        frame_num = int(img_path.stem.split("_")[-1])
        with Image.open(img_path) as im:
            width, height = im.size

        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )
        for obj in frame_boxes.get(frame_num, []):
            bbox = obj["bbox"]
            if not passes_min_size_rule(bbox, min_side_px=min_side_px):
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": obj["category_id"],
                    "bbox": [round(v, 2) for v in bbox],
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_dict = {
        "info": {"description": "Virtual KITTI 2 mapped to BDD100K classes"},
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
    parser = argparse.ArgumentParser(description="Convert Virtual KITTI 2 sequence to BDD100K-aligned COCO JSON.")
    parser.add_argument("--rgb-dir", required=True, help="Path to frames/rgb/Camera_0")
    parser.add_argument("--bbox-txt", required=True, help="Path to bbox.txt")
    parser.add_argument("--info-txt", required=True, help="Path to info.txt")
    parser.add_argument("--output", required=True, help="Output COCO JSON path")
    args = parser.parse_args()

    coco = convert_vkitti2_sequence(args.rgb_dir, args.bbox_txt, args.info_txt, args.output)
    print(f"Converted {len(coco['images'])} VKITTI2 frames -> {args.output}")


if __name__ == "__main__":
    main()
