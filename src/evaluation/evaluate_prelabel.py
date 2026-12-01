"""Official Evaluation Engine for Sim2Real Pre-label Quality (Lead 1).

Computes:
  1. mAP@50, mAP@[50:95], AP_small, AP_medium, AP_large
  2. ΔmAP (After Style Transfer minus Before Style Transfer)
  3. Pre-label Retention Rate (R_retain) & Retained Recall at IoU >= 0.50 and >= 0.75
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.taxonomy import UNIFIED_CLASSES, compute_box_iou_xywh


def _match_predictions_per_class(
    gt_anns: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    iou_thr: float,
    area_range: tuple[float, float] = (0.0, float("inf")),
) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy confidence-sorted 1-to-1 matching for a single category."""
    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    num_valid_gt = 0
    for g in gt_anns:
        area = float(g.get("area", g["bbox"][2] * g["bbox"][3]))
        in_range = area_range[0] <= area < area_range[1]
        gt_by_img.setdefault(int(g["image_id"]), []).append(
            {**g, "_matched": False, "_ignore": not in_range}
        )
        if in_range:
            num_valid_gt += 1

    preds_sorted = sorted(preds, key=lambda x: float(x.get("score", 1.0)), reverse=True)
    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, p in enumerate(preds_sorted):
        img_gts = gt_by_img.get(int(p["image_id"]), [])
        best_iou = 0.0
        best_gt: dict[str, Any] | None = None
        for g in img_gts:
            if g["_matched"]:
                continue
            iou = compute_box_iou_xywh(p["bbox"], g["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt = g

        if best_gt is not None and best_iou >= iou_thr:
            if not best_gt["_ignore"]:
                best_gt["_matched"] = True
                tp[idx] = 1.0
            else:
                best_gt["_matched"] = True  # Ignored area range: neither TP nor FP
        else:
            p_area = float(p["bbox"][2] * p["bbox"][3])
            if area_range[0] <= p_area < area_range[1]:
                fp[idx] = 1.0

    return tp, fp, num_valid_gt


def _compute_ap_101pt(tp: np.ndarray, fp: np.ndarray, num_gt: int) -> float | None:
    if num_gt == 0:
        return None
    if len(tp) == 0:
        return 0.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(num_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Make precision monotonically non-increasing from right to left
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(recalls, recall_thresholds, side="left")
    sampled_prec = np.array([precisions[i] if i < len(precisions) else 0.0 for i in inds])
    return float(np.mean(sampled_prec))


def evaluate_predictions(
    coco_gt: dict[str, Any],
    predictions: list[dict[str, Any]],
    retention_conf_thr: float = 0.40,
    retention_iou_thrs: tuple[float, ...] = (0.50, 0.75),
) -> dict[str, Any]:
    """Evaluate COCO box predictions against Ground Truth."""
    gt_anns = coco_gt["annotations"]
    iou_grid = np.round(np.arange(0.50, 0.96, 0.05), 2)
    area_ranges = {
        "all": (0.0, float("inf")),
        "small": (0.0, 32.0**2),
        "medium": (32.0**2, 96.0**2),
        "large": (96.0**2, float("inf")),
    }

    gt_by_cat: dict[int, list[dict[str, Any]]] = {}
    for g in gt_anns:
        gt_by_cat.setdefault(int(g["category_id"]), []).append(g)

    pred_by_cat: dict[int, list[dict[str, Any]]] = {}
    for p in predictions:
        pred_by_cat.setdefault(int(p["category_id"]), []).append(p)

    active_cats = sorted(gt_by_cat.keys())

    ap50_per_cat: dict[str, float] = {}
    ap50_95_list: list[float] = []
    area_ap_lists: dict[str, list[float]] = {"small": [], "medium": [], "large": []}

    for cid in active_cats:
        c_gts = gt_by_cat[cid]
        c_preds = pred_by_cat.get(cid, [])

        cat_iou_aps: list[float] = []
        for iou_t in iou_grid:
            tp, fp, n_gt = _match_predictions_per_class(c_gts, c_preds, float(iou_t))
            ap = _compute_ap_101pt(tp, fp, n_gt)
            if ap is not None:
                cat_iou_aps.append(ap)
                if np.isclose(iou_t, 0.50):
                    ap50_per_cat[UNIFIED_CLASSES.get(cid, str(cid))] = round(ap * 100.0, 2)

        if cat_iou_aps:
            ap50_95_list.append(float(np.mean(cat_iou_aps)))

        for a_name in ("small", "medium", "large"):
            a_aps: list[float] = []
            for iou_t in iou_grid:
                tp, fp, n_gt = _match_predictions_per_class(
                    c_gts, c_preds, float(iou_t), area_range=area_ranges[a_name]
                )
                ap = _compute_ap_101pt(tp, fp, n_gt)
                if ap is not None:
                    a_aps.append(ap)
            if a_aps:
                area_ap_lists[a_name].append(float(np.mean(a_aps)))

    # Compute Pre-label Retention Rate & Retained GT Recall
    filtered_preds = [p for p in predictions if float(p.get("score", 1.0)) >= retention_conf_thr]
    retention_stats: dict[str, dict[str, float]] = {}
    total_preds_conf = len(filtered_preds)
    total_gt = len(gt_anns)

    f_pred_by_cat: dict[int, list[dict[str, Any]]] = {}
    for p in filtered_preds:
        f_pred_by_cat.setdefault(int(p["category_id"]), []).append(p)

    for r_iou in retention_iou_thrs:
        kept_tp = 0
        for cid in set(gt_by_cat.keys()) | set(f_pred_by_cat.keys()):
            tp, _, _ = _match_predictions_per_class(
                gt_by_cat.get(cid, []), f_pred_by_cat.get(cid, []), float(r_iou)
            )
            kept_tp += int(np.sum(tp))

        retain_rate = (kept_tp / total_preds_conf * 100.0) if total_preds_conf > 0 else 0.0
        retained_recall = (kept_tp / total_gt * 100.0) if total_gt > 0 else 0.0
        key = f"iou_{int(round(r_iou * 100))}"
        retention_stats[key] = {
            "retained_count": kept_tp,
            "total_prelabels_above_conf": total_preds_conf,
            "retention_rate_pct": round(retain_rate, 2),
            "retained_gt_recall_pct": round(retained_recall, 2),
        }

    map50 = float(np.mean(list(ap50_per_cat.values()))) if ap50_per_cat else 0.0
    map50_95 = float(np.mean(ap50_95_list) * 100.0) if ap50_95_list else 0.0

    return {
        "mAP_50": round(map50, 2),
        "mAP_50_95": round(map50_95, 2),
        "AP_small": round(float(np.mean(area_ap_lists["small"]) * 100.0), 2)
        if area_ap_lists["small"]
        else 0.0,
        "AP_medium": round(float(np.mean(area_ap_lists["medium"]) * 100.0), 2)
        if area_ap_lists["medium"]
        else 0.0,
        "AP_large": round(float(np.mean(area_ap_lists["large"]) * 100.0), 2)
        if area_ap_lists["large"]
        else 0.0,
        "per_class_AP50": ap50_per_cat,
        "retention": retention_stats,
    }


def compare_before_after(
    coco_gt: dict[str, Any],
    preds_before: list[dict[str, Any]],
    preds_after: list[dict[str, Any]],
    retention_conf_thr: float = 0.40,
) -> dict[str, Any]:
    before = evaluate_predictions(coco_gt, preds_before, retention_conf_thr=retention_conf_thr)
    after = evaluate_predictions(coco_gt, preds_after, retention_conf_thr=retention_conf_thr)

    delta = {
        "delta_mAP_50": round(after["mAP_50"] - before["mAP_50"], 2),
        "delta_mAP_50_95": round(after["mAP_50_95"] - before["mAP_50_95"], 2),
        "delta_AP_small": round(after["AP_small"] - before["AP_small"], 2),
        "delta_retention_rate_iou50_pct": round(
            after["retention"]["iou_50"]["retention_rate_pct"]
            - before["retention"]["iou_50"]["retention_rate_pct"],
            2,
        ),
        "delta_retained_recall_iou50_pct": round(
            after["retention"]["iou_50"]["retained_gt_recall_pct"]
            - before["retention"]["iou_50"]["retained_gt_recall_pct"],
            2,
        ),
    }
    return {"before": before, "after": after, "delta": delta}


def format_markdown_summary(report: dict[str, Any], method_name: str = "Style Transfer") -> str:
    b, a, d = report["before"], report["after"], report["delta"]
    r_b = b["retention"]["iou_50"]
    r_a = a["retention"]["iou_50"]
    lines = [
        f"### Pre-label Evaluation Summary ({method_name})",
        "",
        "| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |",
        "| :--- | ---: | ---: | ---: |",
        f"| **mAP@50 (%)** | {b['mAP_50']:.2f} | {a['mAP_50']:.2f} | **{d['delta_mAP_50']:+.2f}** |",
        f"| **mAP@[50:95] (%)** | {b['mAP_50_95']:.2f} | {a['mAP_50_95']:.2f} | **{d['delta_mAP_50_95']:+.2f}** |",
        f"| **AP_small (%)** | {b['AP_small']:.2f} | {a['AP_small']:.2f} | **{d['delta_AP_small']:+.2f}** |",
        f"| **Retention Rate @IoU>=0.5 (%)** | {r_b['retention_rate_pct']:.2f} | {r_a['retention_rate_pct']:.2f} | **{d['delta_retention_rate_iou50_pct']:+.2f}** |",
        f"| **Retained GT Recall @IoU>=0.5 (%)** | {r_b['retained_gt_recall_pct']:.2f} | {r_a['retained_gt_recall_pct']:.2f} | **{d['delta_retained_recall_iou50_pct']:+.2f}** |",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ΔmAP and Pre-label Retention Rate.")
    parser.add_argument("--gt", required=True, help="Path to Ground Truth BDD100K-aligned COCO JSON.")
    parser.add_argument("--pred-before", required=True, help="Predictions JSON before style transfer.")
    parser.add_argument("--pred-after", required=True, help="Predictions JSON after style transfer.")
    parser.add_argument("--method-name", default="Style Transfer")
    parser.add_argument("--conf-thr", type=float, default=0.40)
    parser.add_argument("--out-json", default="outputs/metrics/eval_summary.json")
    args = parser.parse_args()

    with open(args.gt, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)
    with open(args.pred_before, "r", encoding="utf-8") as f:
        preds_before = json.load(f)
    with open(args.pred_after, "r", encoding="utf-8") as f:
        preds_after = json.load(f)

    report = compare_before_after(
        coco_gt, preds_before, preds_after, retention_conf_thr=args.conf_thr
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(format_markdown_summary(report, method_name=args.method_name))
    print(f"\nSaved full JSON metrics -> {out_path}")


if __name__ == "__main__":
    main()
