"""Pre-labeler Inference Runner exporting COCO Predictions JSON (Lead 1).

Runs a pre-trained YOLO / YOLO-seg detector on a directory of images (raw Sim or Stylized)
and maps COCO 80-class IDs (or custom 11-class IDs) into our unified 11-class schema.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Standard COCO-80 index -> Unified 11-class ID
COCO80_TO_UNIFIED11: dict[int, int] = {
    0: 8,   # person -> Pedestrian (merged into Motorcyclist/Cyclist if overlapping 2-wheeler)
    1: 6,   # bicycle -> Bicycle
    2: 0,   # car -> Car
    3: 4,   # motorcycle -> Motorcycle
    5: 1,   # bus -> Bus
    7: 2,   # truck -> Truck
    9: 10,  # traffic light -> Traffic light
    11: 9,  # stop sign -> Sign
}


def run_yolo_prelabeler(
    image_dir: str | Path,
    coco_gt_path: str | Path,
    output_pred_json: str | Path,
    weights: str = "yolov8m.pt",
    conf: float = 0.25,
    is_custom_11class: bool = False,
) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    with open(coco_gt_path, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)

    name_to_id = {img["file_name"]: int(img["id"]) for img in coco_gt["images"]}
    model = YOLO(weights)
    img_folder = Path(image_dir)

    predictions: list[dict[str, Any]] = []
    for fname, img_id in name_to_id.items():
        img_path = img_folder / fname
        if not img_path.exists():
            continue
        results = model.predict(source=str(img_path), conf=conf, verbose=False)
        for res in results:
            if res.boxes is None:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), score, raw_cid in zip(xyxy, confs, clss):
                mapped_cid = int(raw_cid) if is_custom_11class else COCO80_TO_UNIFIED11.get(int(raw_cid))
                if mapped_cid is None:
                    continue
                predictions.append(
                    {
                        "image_id": img_id,
                        "category_id": mapped_cid,
                        "bbox": [
                            round(float(x1), 2),
                            round(float(y1), 2),
                            round(float(x2 - x1), 2),
                            round(float(y2 - y1), 2),
                        ],
                        "score": round(float(score), 4),
                    }
                )

    out_path = Path(output_pred_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)

    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate COCO pre-labels on Sim or Stylized images.")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--coco-gt", required=True, help="COCO GT JSON (for image_id mapping).")
    parser.add_argument("--out-pred", required=True, help="Output COCO predictions JSON.")
    parser.add_argument("--weights", default="yolov8m.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--custom-11class", action="store_true")
    args = parser.parse_args()

    preds = run_yolo_prelabeler(
        image_dir=args.image_dir,
        coco_gt_path=args.coco_gt,
        output_pred_json=args.out_pred,
        weights=args.weights,
        conf=args.conf,
        is_custom_11class=args.custom_11class,
    )
    print(f"Generated {len(preds)} pre-label predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
