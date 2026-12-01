"""Geometric & Semantic Consistency Gate for Stylized Synthetic Labels (Novelty 2 — Lead 1).

Filters out synthetic ground-truth annotations whose underlying object disappeared or warped
heavily during aggressive style transfer (CycleGAN / high-strength SDEdit).
"""

from __future__ import annotations

from typing import Any

from src.data.taxonomy import compute_box_iou_xywh


def filter_corrupted_gt_annotations(
    coco_gt: dict[str, Any],
    stylized_verif_preds: list[dict[str, Any]],
    min_consistency_iou: float = 0.50,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Keep GT annotations on stylized images that remain geometrically consistent.

    Args:
        coco_gt: Original simulator COCO Ground Truth dictionary.
        stylized_verif_preds: Detector predictions extracted from the stylized image.
        min_consistency_iou: Minimum IoU required to confirm the object was not erased/warped.
    """
    preds_by_img: dict[int, list[dict[str, Any]]] = {}
    for p in stylized_verif_preds:
        preds_by_img.setdefault(int(p["image_id"]), []).append(p)

    kept_anns: list[dict[str, Any]] = []
    dropped_count = 0

    for ann in coco_gt["annotations"]:
        img_preds = preds_by_img.get(int(ann["image_id"]), [])
        best_iou = max(
            (compute_box_iou_xywh(ann["bbox"], p["bbox"]) for p in img_preds),
            default=0.0,
        )
        if best_iou >= min_consistency_iou:
            kept_anns.append(ann)
        else:
            dropped_count += 1

    total = len(coco_gt["annotations"])
    preservation_rate = (len(kept_anns) / total * 100.0) if total > 0 else 100.0
    filtered_coco = {**coco_gt, "annotations": kept_anns}
    stats = {
        "total_sim_gt": total,
        "kept_sim_gt": len(kept_anns),
        "dropped_hallucinated_gt": dropped_count,
        "label_preservation_rate_pct": round(preservation_rate, 2),
    }
    return filtered_coco, stats
