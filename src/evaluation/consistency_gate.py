"""Geometric & Semantic Consistency Gate for Stylized Synthetic Labels (Novelty 2 — Lead 1).

Audits synthetic ground-truth 2D bounding boxes against predictions on stylized images
to measure the Label Preservation Rate and identify objects erased or warped by aggressive
style transfer (CycleGAN / high-strength SDEdit).

IMPORTANT EVALUATION RULE:
  Do NOT replace the official Ground Truth in `evaluate_prelabel.py` with filtered GT
  to artificially inflate mAP. Report consistency gate statistics separately as an audit
  metric, and use `filtered_coco` only for downstream detector training experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data.taxonomy import UNIFIED_CLASSES, compute_box_iou_xywh
from src.evaluation.config import (
    filter_coco_by_manifest,
    load_experiment_config,
    load_manifest_entries,
)


def filter_corrupted_gt_annotations(
    coco_gt: dict[str, Any],
    stylized_verif_preds: list[dict[str, Any]],
    min_consistency_iou: float = 0.50,
    require_same_class: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Keep GT annotations on stylized images that remain geometrically & semantically consistent.

    Args:
        coco_gt: Original simulator COCO Ground Truth dictionary.
        stylized_verif_preds: Detector predictions extracted from the stylized image.
        min_consistency_iou: Minimum Box IoU required to confirm the object was not erased/warped.
        require_same_class: If True, verification prediction must also match `category_id`.
    """
    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    for p in stylized_verif_preds:
        preds_by_img.setdefault(int(p["image_id"]), []).append(p)

    kept_anns: list[dict[str, Any]] = []
    dropped_anns: list[dict[str, Any]] = []

    per_class_totals = {cid: 0 for cid in UNIFIED_CLASSES}
    per_class_kept = {cid: 0 for cid in UNIFIED_CLASSES}

    for ann in coco_gt.get("annotations", []):
        cid = int(ann["category_id"])
        if cid in per_class_totals:
            per_class_totals[cid] += 1

        img_preds = preds_by_img.get(int(ann["image_id"]), [])
        candidates = (
            [p for p in img_preds if int(p["category_id"]) == cid]
            if require_same_class
            else img_preds
        )
        best_iou = max(
            (compute_box_iou_xywh(ann["bbox"], p["bbox"]) for p in candidates),
            default=0.0,
        )
        if best_iou >= min_consistency_iou:
            kept_anns.append(ann)
            if cid in per_class_kept:
                per_class_kept[cid] += 1
        else:
            dropped_anns.append(ann)

    total = len(coco_gt.get("annotations", []))
    preservation_rate = (len(kept_anns) / total * 100.0) if total > 0 else 100.0

    per_class_stats: dict[str, dict[str, Any]] = {}
    for cid, cname in UNIFIED_CLASSES.items():
        c_total = per_class_totals[cid]
        c_kept = per_class_kept[cid]
        per_class_stats[cname] = {
            "total_gt": c_total,
            "kept_gt": c_kept,
            "dropped_gt": c_total - c_kept,
            "preservation_rate_pct": round(c_kept / c_total * 100.0, 2) if c_total > 0 else None,
        }

    filtered_coco = {**coco_gt, "annotations": kept_anns}
    stats: dict[str, Any] = {
        "min_consistency_iou": min_consistency_iou,
        "require_same_class": require_same_class,
        "total_sim_gt": total,
        "kept_sim_gt": len(kept_anns),
        "dropped_hallucinated_gt": len(dropped_anns),
        "label_preservation_rate_pct": round(preservation_rate, 2),
        "per_class_preservation": per_class_stats,
    }
    return filtered_coco, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit label preservation rate on stylized images via Consistency Gate."
    )
    parser.add_argument("--gt", required=True, help="Original Simulator COCO GT JSON.")
    parser.add_argument("--verif-pred", required=True, help="Predictions JSON on stylized images.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Experiment YAML path.")
    parser.add_argument("--manifest", default=None, help="Optional split manifest (.txt or .json).")
    parser.add_argument("--iou-thr", type=float, default=None, help="Consistency Box IoU threshold.")
    parser.add_argument(
        "--class-agnostic",
        action="store_true",
        help="Match geometric overlap only without requiring identical category_id.",
    )
    parser.add_argument(
        "--out-report",
        default="outputs/metrics/consistency_gate_report.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--out-filtered-gt",
        default=None,
        help="Optional path to save filtered COCO GT (for downstream training only).",
    )
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    eval_cfg = cfg.get("evaluation", {})
    iou_thr = (
        args.iou_thr
        if args.iou_thr is not None
        else float(eval_cfg.get("consistency_iou_threshold", 0.50))
    )

    with open(args.gt, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)
    if args.manifest is not None:
        coco_gt = filter_coco_by_manifest(coco_gt, load_manifest_entries(args.manifest))

    with open(args.verif_pred, "r", encoding="utf-8") as f:
        verif_preds = json.load(f)

    filtered_coco, stats = filter_corrupted_gt_annotations(
        coco_gt=coco_gt,
        stylized_verif_preds=verif_preds,
        min_consistency_iou=iou_thr,
        require_same_class=not args.class_agnostic,
    )

    report_path = Path(args.out_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    if args.out_filtered_gt:
        filt_path = Path(args.out_filtered_gt)
        filt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(filt_path, "w", encoding="utf-8") as f:
            json.dump(filtered_coco, f, indent=2, ensure_ascii=False)

    print(
        f"Consistency Gate @IoU>={iou_thr:.2f}: kept {stats['kept_sim_gt']}/{stats['total_sim_gt']} "
        f"({stats['label_preservation_rate_pct']:.2f}%) -> {report_path}"
    )


if __name__ == "__main__":
    main()
