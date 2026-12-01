"""Pre-labeler Inference Runner exporting BDD100K 10-Class COCO Predictions JSON (Lead 1).

Runs a pre-trained 2D Object Detector (YOLO / RT-DETR, either COCO-80 or BDD100K-10 trained)
on a directory of images (raw Sim or Stylized) and outputs standardized COCO predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Standard COCO-80 index -> BDD100K 10-class ID
COCO80_TO_BDD10: dict[int, int] = {
    0: 0,   # person -> pedestrian
    1: 7,   # bicycle -> bicycle
    2: 2,   # car -> car
    3: 6,   # motorcycle -> motorcycle
    5: 4,   # bus -> bus
    6: 5,   # train -> train
    7: 3,   # truck -> truck
    9: 8,   # traffic light -> traffic light
    11: 9,  # stop sign -> traffic sign
}


def run_yolo_prelabeler(
    image_dir: str | Path,
    coco_gt_path: str | Path,
    output_pred_json: str | Path,
    weights: str = "yolov8m.pt",
    conf: float = 0.25,
    is_bdd10_weights: bool = False,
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
                mapped_cid = int(raw_cid) if is_bdd10_weights else COCO80_TO_BDD10.get(int(raw_cid))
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
    parser.add_argument("--bdd10-weights", action="store_true", help="Set if detector was trained on BDD100K 10 classes.")
    args = parser.parse_args()

    preds = run_yolo_prelabeler(
        image_dir=args.image_dir,
        coco_gt_path=args.coco_gt,
        output_pred_json=args.out_pred,
        weights=args.weights,
        conf=args.conf,
        is_bdd10_weights=args.bdd10_weights,
    )
    print(f"Generated {len(preds)} pre-label predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
