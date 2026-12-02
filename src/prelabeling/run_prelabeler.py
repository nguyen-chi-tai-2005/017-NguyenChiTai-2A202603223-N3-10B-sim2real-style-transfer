"""Pre-labeler Inference Runner exporting BDD100K 10-Class COCO Predictions JSON (Lead 1).

Runs a pre-trained 2D Object Detector (YOLO / RT-DETR, either COCO-80 or BDD100K-10 trained)
on a directory of images (raw Sim or Stylized), logs reproducibility metadata (checkpoint,
thresholds, missing images, runtime, and 10-class coverage table), and outputs standardized
COCO 2D BBox predictions.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.taxonomy import UNIFIED_CLASSES, bbox_xywh_to_xyxy
from src.evaluation.config import (
    filter_coco_by_manifest,
    load_experiment_config,
    load_manifest_entries,
)

# Standard COCO-80 index -> BDD100K 10-class ID
COCO80_TO_BDD10: dict[int, int] = {
    0: 0,   # person -> pedestrian (upgraded to rider=1 via spatial heuristic when on bike/moto)
    1: 7,   # bicycle -> bicycle
    2: 2,   # car -> car
    3: 6,   # motorcycle -> motorcycle
    5: 4,   # bus -> bus
    6: 5,   # train -> train
    7: 3,   # truck -> truck
    9: 8,   # traffic light -> traffic light
    11: 9,  # stop sign -> traffic sign (partial coverage in COCO-80)
}


def get_class_coverage_summary(
    is_bdd10_weights: bool = False,
    infer_rider_heuristic: bool = True,
) -> dict[str, dict[str, Any]]:
    """Return explicit 10-class support status for Day-1 checkpoint auditing."""
    coverage: dict[str, dict[str, Any]] = {}
    for cid, cname in UNIFIED_CLASSES.items():
        if is_bdd10_weights:
            coverage[cname] = {
                "category_id": cid,
                "status": "native",
                "note": "Direct BDD100K 10-class detector head",
            }
        elif cid == 1:  # rider
            coverage[cname] = {
                "category_id": cid,
                "status": "heuristic" if infer_rider_heuristic else "unsupported",
                "note": (
                    "Reclassified from COCO person overlapping bicycle/motorcycle"
                    if infer_rider_heuristic
                    else "Missing in COCO-80 (requires --bdd10-weights or rider heuristic)"
                ),
            }
        elif cid == 9:  # traffic sign
            coverage[cname] = {
                "category_id": cid,
                "status": "partial",
                "note": "COCO-80 maps 'stop sign' (11) only; non-stop signs require BDD100K weights",
            }
        else:
            coverage[cname] = {
                "category_id": cid,
                "status": "native",
                "note": "Direct 1-to-1 mapping from COCO-80",
            }
    return coverage


def reclassify_coco_riders(
    image_preds: list[dict[str, Any]],
    min_horiz_overlap_ratio: float = 0.45,
    min_box_overlap_small_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    """Upgrade COCO `pedestrian` (0) boxes straddling a `motorcycle` (6) or `bicycle` (7) to `rider` (1)."""
    cycles = [p for p in image_preds if int(p["category_id"]) in (6, 7)]
    if not cycles:
        return image_preds

    updated: list[dict[str, Any]] = []
    for pred in image_preds:
        if int(pred["category_id"]) != 0:
            updated.append(pred)
            continue

        px1, py1, px2, py2 = bbox_xywh_to_xyxy(pred["bbox"])
        pw = max(0.0, px2 - px1)
        ph = max(0.0, py2 - py1)
        p_area = pw * ph
        is_rider = False

        if p_area > 0.0:
            for cyc in cycles:
                cx1, cy1, cx2, cy2 = bbox_xywh_to_xyxy(cyc["bbox"])
                cw = max(0.0, cx2 - cx1)
                ch = max(0.0, cy2 - cy1)
                c_area = cw * ch
                if c_area <= 0.0:
                    continue

                inter_w = max(0.0, min(px2, cx2) - max(px1, cx1))
                inter_h = max(0.0, min(py2, cy2) - max(py1, cy1))
                inter_area = inter_w * inter_h

                horiz_ratio = inter_w / max(min(pw, cw), 1e-6)
                overlap_small = inter_area / max(min(p_area, c_area), 1e-6)
                vertically_mounted = (py1 < cy2) and (py2 >= cy1 + 0.20 * ch)

                if horiz_ratio >= min_horiz_overlap_ratio and overlap_small >= min_box_overlap_small_ratio and vertically_mounted:
                    is_rider = True
                    break

        if is_rider:
            updated.append({**pred, "category_id": 1})
        else:
            updated.append(pred)
    return updated


def run_yolo_prelabeler(
    image_dir: str | Path,
    coco_gt_path: str | Path,
    output_pred_json: str | Path,
    weights: str = "yolov8m.pt",
    conf: float = 0.25,
    nms_iou: float = 0.60,
    is_bdd10_weights: bool = False,
    infer_rider_heuristic: bool = True,
    manifest_path: str | Path | None = None,
    meta_out_json: str | Path | None = None,
    detector_fn: Callable[[Path], list[tuple[list[float], float, int]]] | None = None,
) -> list[dict[str, Any]]:
    """Run 2D BBox pre-labeling on `image_dir` aligned to `coco_gt_path` image IDs.

    Args:
        detector_fn: Optional callable `(img_path) -> list[([x1, y1, x2, y2], score, raw_cls_id)]`
            for deterministic unit testing without loading Ultralytics weights.
    """
    with open(coco_gt_path, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)

    if manifest_path is not None:
        entries = load_manifest_entries(manifest_path)
        coco_gt = filter_coco_by_manifest(coco_gt, entries)

    name_to_id = {str(img["file_name"]): int(img["id"]) for img in coco_gt.get("images", [])}

    if detector_fn is None:
        from ultralytics import YOLO

        model = YOLO(weights)

        def _yolo_infer(img_p: Path) -> list[tuple[list[float], float, int]]:
            results = model.predict(source=str(img_p), conf=conf, iou=nms_iou, verbose=False)
            raw_dets: list[tuple[list[float], float, int]] = []
            for res in results:
                if res.boxes is None:
                    continue
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, score, raw_cid in zip(xyxy, confs, clss):
                    raw_dets.append(([float(v) for v in box], float(score), int(raw_cid)))
            return raw_dets

        infer = _yolo_infer
    else:
        infer = detector_fn

    img_folder = Path(image_dir)
    predictions: list[dict[str, Any]] = []
    missing_images: list[str] = []
    processed_count = 0

    t_start = time.perf_counter()
    for fname, img_id in name_to_id.items():
        img_path = img_folder / fname
        if not img_path.exists():
            missing_images.append(fname)
            continue

        processed_count += 1
        img_preds: list[dict[str, Any]] = []
        for (x1, y1, x2, y2), score, raw_cid in infer(img_path):
            if float(score) < conf:
                continue
            mapped_cid = int(raw_cid) if is_bdd10_weights else COCO80_TO_BDD10.get(int(raw_cid))
            if mapped_cid is None:
                continue
            img_preds.append(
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

        if not is_bdd10_weights and infer_rider_heuristic:
            img_preds = reclassify_coco_riders(img_preds)

        predictions.extend(img_preds)

    elapsed_sec = time.perf_counter() - t_start
    out_path = Path(output_pred_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)

    pred_counts_per_class = {
        cname: sum(1 for p in predictions if int(p["category_id"]) == cid)
        for cid, cname in UNIFIED_CLASSES.items()
    }

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image_dir": str(image_dir),
        "coco_gt_path": str(coco_gt_path),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "output_pred_json": str(out_path),
        "weights": weights,
        "is_bdd10_weights": is_bdd10_weights,
        "infer_rider_heuristic": infer_rider_heuristic if not is_bdd10_weights else False,
        "confidence_threshold": conf,
        "nms_iou_threshold": nms_iou,
        "num_target_images": len(name_to_id),
        "num_processed_images": processed_count,
        "num_missing_images": len(missing_images),
        "missing_images": missing_images,
        "num_predictions": len(predictions),
        "predictions_per_class": pred_counts_per_class,
        "elapsed_seconds": round(elapsed_sec, 4),
        "ms_per_image": round((elapsed_sec * 1000.0 / processed_count), 2) if processed_count > 0 else 0.0,
        "class_coverage": get_class_coverage_summary(is_bdd10_weights, infer_rider_heuristic),
    }

    meta_path = Path(meta_out_json) if meta_out_json else out_path.with_suffix(".meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BDD100K 10-class COCO 2D BBox pre-labels.")
    parser.add_argument("--image-dir", required=True, help="Directory of raw Sim or Stylized images.")
    parser.add_argument("--coco-gt", required=True, help="COCO GT JSON (for image_id mapping).")
    parser.add_argument("--out-pred", required=True, help="Output COCO predictions JSON.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Experiment YAML path.")
    parser.add_argument("--manifest", default=None, help="Optional split manifest (.txt or .json).")
    parser.add_argument("--weights", default=None, help="Detector weights (.pt); overrides config.")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold; overrides config.")
    parser.add_argument("--nms-iou", type=float, default=None, help="NMS IoU threshold; overrides config.")
    parser.add_argument("--bdd10-weights", action="store_true", help="Set if detector is trained on BDD100K 10 classes.")
    parser.add_argument("--no-rider-heuristic", action="store_true", help="Disable COCO person->rider spatial heuristic.")
    parser.add_argument("--meta-out", default=None, help="Optional path for run metadata JSON.")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    pre_cfg = cfg.get("prelabeling", {})

    weights = args.weights if args.weights is not None else str(pre_cfg.get("detector_weights", "yolov8m.pt"))
    conf = args.conf if args.conf is not None else float(pre_cfg.get("confidence_threshold", 0.25))
    nms_iou = args.nms_iou if args.nms_iou is not None else float(pre_cfg.get("nms_iou_threshold", 0.60))
    is_bdd10 = bool(args.bdd10_weights or pre_cfg.get("is_bdd10_weights", False))
    infer_rider = not args.no_rider_heuristic and bool(pre_cfg.get("infer_rider_heuristic", True))

    preds = run_yolo_prelabeler(
        image_dir=args.image_dir,
        coco_gt_path=args.coco_gt,
        output_pred_json=args.out_pred,
        weights=weights,
        conf=conf,
        nms_iou=nms_iou,
        is_bdd10_weights=is_bdd10,
        infer_rider_heuristic=infer_rider,
        manifest_path=args.manifest,
        meta_out_json=args.meta_out,
    )
    print(f"Generated {len(preds)} pre-label predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
