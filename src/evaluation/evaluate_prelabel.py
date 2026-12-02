"""Official Evaluation Engine for Sim2Real Pre-label Quality (Lead 1).

Evaluates 2D BBox predictions on the locked 10-class BDD100K schema:
  1. Box mAP@[50:95] (primary metric), mAP@50, AP_small, AP_medium, AP_large
  2. ΔmAP (After Style Transfer minus Before Style Transfer) or Baseline-only lock
  3. Pre-label Retention Rate (precision at locked confidence/IoU), Retained GT Recall,
     F1, and explicit numerators/denominators
  4. Full 10-class audit table with GT counts and explicit `None` (`N/A`) for 0-GT classes
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.data.taxonomy import UNIFIED_CLASSES, compute_box_iou_xywh
from src.evaluation.config import (
    filter_coco_by_manifest,
    load_experiment_config,
    load_manifest_entries,
)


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
    """Evaluate COCO 2D BBox predictions against Ground Truth across all 10 BDD100K classes."""
    valid_img_ids = {int(img["id"]) for img in coco_gt.get("images", [])}
    gt_anns = [
        g for g in coco_gt.get("annotations", [])
        if not valid_img_ids or int(g["image_id"]) in valid_img_ids
    ]
    preds = [
        p for p in predictions
        if not valid_img_ids or int(p["image_id"]) in valid_img_ids
    ]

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
    for p in preds:
        pred_by_cat.setdefault(int(p["category_id"]), []).append(p)

    gt_area_counts = {
        a_name: sum(
            1
            for g in gt_anns
            if area_ranges[a_name][0]
            <= float(g.get("area", g["bbox"][2] * g["bbox"][3]))
            < area_ranges[a_name][1]
        )
        for a_name in ("small", "medium", "large")
    }

    ap50_per_cat: dict[str, float] = {}
    ap50_95_list: list[float] = []
    area_ap_lists: dict[str, list[float]] = {"small": [], "medium": [], "large": []}
    per_class_details: dict[str, dict[str, Any]] = {}

    all_class_ids = sorted(set(UNIFIED_CLASSES.keys()) | set(gt_by_cat.keys()))
    for cid in all_class_ids:
        cname = UNIFIED_CLASSES.get(cid, str(cid))
        c_gts = gt_by_cat.get(cid, [])
        c_preds = pred_by_cat.get(cid, [])

        if not c_gts:
            per_class_details[cname] = {
                "category_id": cid,
                "gt_count": 0,
                "pred_count": len(c_preds),
                "AP_50": None,
                "AP_50_95": None,
            }
            continue

        cat_iou_aps: list[float] = []
        cat_ap50_val: float | None = None
        for iou_t in iou_grid:
            tp, fp, n_gt = _match_predictions_per_class(c_gts, c_preds, float(iou_t))
            ap = _compute_ap_101pt(tp, fp, n_gt)
            if ap is not None:
                cat_iou_aps.append(ap)
                if np.isclose(iou_t, 0.50):
                    cat_ap50_val = round(ap * 100.0, 2)
                    ap50_per_cat[cname] = cat_ap50_val

        cat_ap50_95_val: float | None = None
        if cat_iou_aps:
            mean_ap = float(np.mean(cat_iou_aps))
            ap50_95_list.append(mean_ap)
            cat_ap50_95_val = round(mean_ap * 100.0, 2)

        per_class_details[cname] = {
            "category_id": cid,
            "gt_count": len(c_gts),
            "pred_count": len(c_preds),
            "AP_50": cat_ap50_val,
            "AP_50_95": cat_ap50_95_val,
        }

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

    # Compute Pre-label Retention Rate (Precision), Retained GT Recall & F1 at fixed thresholds
    filtered_preds = [p for p in preds if float(p.get("score", 1.0)) >= retention_conf_thr]
    retention_stats: dict[str, dict[str, Any]] = {}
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
        f1_pct = (
            (2.0 * retain_rate * retained_recall / (retain_rate + retained_recall))
            if (retain_rate + retained_recall) > 0.0
            else 0.0
        )
        key = f"iou_{round(r_iou * 100)}"
        retention_stats[key] = {
            "confidence_threshold": retention_conf_thr,
            "iou_threshold": float(r_iou),
            "retained_count": kept_tp,
            "false_positives_above_conf": max(0, total_preds_conf - kept_tp),
            "missed_gt_count": max(0, total_gt - kept_tp),
            "total_prelabels_above_conf": total_preds_conf,
            "total_gt": total_gt,
            "retention_rate_pct": round(retain_rate, 2),
            "retained_gt_recall_pct": round(retained_recall, 2),
            "f1_pct": round(f1_pct, 2),
        }

    map50 = float(np.mean(list(ap50_per_cat.values()))) if ap50_per_cat else 0.0
    map50_95 = float(np.mean(ap50_95_list) * 100.0) if ap50_95_list else 0.0

    missing_gt_classes = [
        cname for cname, info in per_class_details.items() if info["gt_count"] == 0
    ]

    return {
        "num_images": len(coco_gt.get("images", [])),
        "total_gt": total_gt,
        "total_predictions": len(preds),
        "num_active_gt_classes": len(ap50_per_cat),
        "missing_gt_classes": missing_gt_classes,
        "gt_area_counts": gt_area_counts,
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
        "per_class_details": per_class_details,
        "retention": retention_stats,
    }


def compare_before_after(
    coco_gt: dict[str, Any],
    preds_before: list[dict[str, Any]],
    preds_after: list[dict[str, Any]],
    retention_conf_thr: float = 0.40,
    retention_iou_thrs: tuple[float, ...] = (0.50, 0.75),
) -> dict[str, Any]:
    before = evaluate_predictions(
        coco_gt,
        preds_before,
        retention_conf_thr=retention_conf_thr,
        retention_iou_thrs=retention_iou_thrs,
    )
    after = evaluate_predictions(
        coco_gt,
        preds_after,
        retention_conf_thr=retention_conf_thr,
        retention_iou_thrs=retention_iou_thrs,
    )

    per_class_delta_ap50: dict[str, float | None] = {}
    for cname in before["per_class_details"]:
        b_ap = before["per_class_details"][cname]["AP_50"]
        a_ap = after["per_class_details"][cname]["AP_50"]
        per_class_delta_ap50[cname] = (
            round(a_ap - b_ap, 2) if (b_ap is not None and a_ap is not None) else None
        )

    delta = {
        "delta_mAP_50": round(after["mAP_50"] - before["mAP_50"], 2),
        "delta_mAP_50_95": round(after["mAP_50_95"] - before["mAP_50_95"], 2),
        "delta_AP_small": round(after["AP_small"] - before["AP_small"], 2),
        "delta_AP_medium": round(after["AP_medium"] - before["AP_medium"], 2),
        "delta_AP_large": round(after["AP_large"] - before["AP_large"], 2),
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
        "per_class_delta_AP50": per_class_delta_ap50,
    }
    return {"before": before, "after": after, "delta": delta}


def format_baseline_markdown_summary(
    metrics: dict[str, Any],
    label: str = "Sim Raw Baseline",
) -> str:
    """Format standalone Baseline lock table (Day 1-3 before stylized images arrive)."""
    r50 = metrics["retention"]["iou_50"]
    lines = [
        f"### Pre-label Baseline Summary ({label})",
        "",
        (
            f"- **Images evaluated:** {metrics['num_images']} | **Total GT boxes:** {metrics['total_gt']} "
            f"| **Active classes:** {metrics['num_active_gt_classes']}/10"
        ),
        f"- **Classes with 0 GT (`N/A`):** {', '.join(metrics['missing_gt_classes']) or 'None'}",
        "",
        "| Metric | Value | Denominator / Note |",
        "| :--- | ---: | :--- |",
        f"| **mAP@[50:95] (%)** *(Primary)* | **{metrics['mAP_50_95']:.2f}** | Mean over {metrics['num_active_gt_classes']} active classes |",
        f"| **mAP@50 (%)** | {metrics['mAP_50']:.2f} | IoU >= 0.50 |",
        f"| **AP_small (%)** | {metrics['AP_small']:.2f} | GT small count = {metrics['gt_area_counts']['small']} |",
        f"| **Retention Rate @IoU>=0.5 (%)** | {r50['retention_rate_pct']:.2f} | {r50['retained_count']} / {r50['total_prelabels_above_conf']} preds (conf >= {r50['confidence_threshold']:.2f}) |",
        f"| **Retained GT Recall @IoU>=0.5 (%)** | {r50['retained_gt_recall_pct']:.2f} | {r50['retained_count']} / {r50['total_gt']} GT boxes |",
        "",
        "| Class (BDD100K 10) | GT Count | Pred Count | AP@50 (%) | AP@[50:95] (%) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cname, info in metrics["per_class_details"].items():
        ap50_str = f"{info['AP_50']:.2f}" if info["AP_50"] is not None else "N/A"
        ap5095_str = f"{info['AP_50_95']:.2f}" if info["AP_50_95"] is not None else "N/A"
        lines.append(
            f"| `{cname}` | {info['gt_count']} | {info['pred_count']} | {ap50_str} | {ap5095_str} |"
        )
    return "\n".join(lines)


def format_markdown_summary(report: dict[str, Any], method_name: str = "Style Transfer") -> str:
    b, a, d = report["before"], report["after"], report["delta"]
    r_b = b["retention"]["iou_50"]
    r_a = a["retention"]["iou_50"]
    lines = [
        f"### Pre-label Evaluation Summary ({method_name})",
        "",
        (
            f"- **Images:** {b['num_images']} | **Total GT:** {b['total_gt']} "
            f"| **Active classes:** {b['num_active_gt_classes']}/10 "
            f"| **0-GT classes (`N/A`):** {', '.join(b['missing_gt_classes']) or 'None'}"
        ),
        "",
        "| Metric | Before (Sim Raw) | After (Stylized) | Delta (After - Before) |",
        "| :--- | ---: | ---: | ---: |",
        f"| **mAP@[50:95] (%)** *(Primary)* | {b['mAP_50_95']:.2f} | {a['mAP_50_95']:.2f} | **{d['delta_mAP_50_95']:+.2f}** |",
        f"| **mAP@50 (%)** | {b['mAP_50']:.2f} | {a['mAP_50']:.2f} | **{d['delta_mAP_50']:+.2f}** |",
        f"| **AP_small (%)** (n={b['gt_area_counts']['small']}) | {b['AP_small']:.2f} | {a['AP_small']:.2f} | **{d['delta_AP_small']:+.2f}** |",
        f"| **Retention Rate @IoU>=0.5 (%)** | {r_b['retention_rate_pct']:.2f} ({r_b['retained_count']}/{r_b['total_prelabels_above_conf']}) | {r_a['retention_rate_pct']:.2f} ({r_a['retained_count']}/{r_a['total_prelabels_above_conf']}) | **{d['delta_retention_rate_iou50_pct']:+.2f}** |",
        f"| **Retained GT Recall @IoU>=0.5 (%)** | {r_b['retained_gt_recall_pct']:.2f} ({r_b['retained_count']}/{r_b['total_gt']}) | {r_a['retained_gt_recall_pct']:.2f} ({r_a['retained_count']}/{r_a['total_gt']}) | **{d['delta_retained_recall_iou50_pct']:+.2f}** |",
        "",
        "| Class (BDD100K 10) | GT Count | Before AP@50 | After AP@50 | Delta AP@50 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cname, b_info in b["per_class_details"].items():
        a_info = a["per_class_details"][cname]
        d_val = d["per_class_delta_AP50"][cname]
        if b_info["AP_50"] is None:
            lines.append(f"| `{cname}` | 0 | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| `{cname}` | {b_info['gt_count']} | {b_info['AP_50']:.2f} | "
                f"{a_info['AP_50']:.2f} | **{d_val:+.2f}** |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate 2D Box ΔmAP and Pre-label Retention Rate (supports Baseline-only or Before/After)."
    )
    parser.add_argument("--gt", required=True, help="Path to Ground Truth BDD100K-aligned COCO JSON.")
    parser.add_argument("--pred-before", required=True, help="Predictions JSON before style transfer.")
    parser.add_argument(
        "--pred-after",
        default=None,
        help="Predictions JSON after style transfer (omit on Day 1-3 to lock Baseline only).",
    )
    parser.add_argument("--config", default="configs/experiment.yaml", help="Experiment YAML path.")
    parser.add_argument("--manifest", default=None, help="Optional split manifest (.txt or .json).")
    parser.add_argument("--method-name", default="Style Transfer")
    parser.add_argument("--conf-thr", type=float, default=None, help="Retention confidence threshold.")
    parser.add_argument("--out-json", default="outputs/metrics/eval_summary.json")
    parser.add_argument("--out-md", default=None, help="Optional path to save Markdown summary table.")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    eval_cfg = cfg.get("evaluation", {})
    conf_thr = (
        args.conf_thr
        if args.conf_thr is not None
        else float(eval_cfg.get("retention_conf_threshold", 0.40))
    )
    raw_ious = eval_cfg.get("retention_iou_thresholds", [0.50, 0.75])
    iou_thrs = tuple(float(x) for x in raw_ious)

    with open(args.gt, "r", encoding="utf-8") as f:
        coco_gt = json.load(f)
    if args.manifest is not None:
        coco_gt = filter_coco_by_manifest(coco_gt, load_manifest_entries(args.manifest))

    with open(args.pred_before, "r", encoding="utf-8") as f:
        preds_before = json.load(f)

    run_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gt_path": args.gt,
        "manifest_path": args.manifest,
        "pred_before_path": args.pred_before,
        "pred_after_path": args.pred_after,
        "method_name": args.method_name,
        "retention_conf_threshold": conf_thr,
        "retention_iou_thresholds": list(iou_thrs),
    }

    if args.pred_after is None:
        baseline_metrics = evaluate_predictions(
            coco_gt,
            preds_before,
            retention_conf_thr=conf_thr,
            retention_iou_thrs=iou_thrs,
        )
        payload: dict[str, Any] = {"mode": "baseline_only", "metadata": run_meta, "baseline": baseline_metrics}
        md_text = format_baseline_markdown_summary(baseline_metrics, label=args.method_name)
    else:
        with open(args.pred_after, "r", encoding="utf-8") as f:
            preds_after = json.load(f)
        report = compare_before_after(
            coco_gt,
            preds_before,
            preds_after,
            retention_conf_thr=conf_thr,
            retention_iou_thrs=iou_thrs,
        )
        payload = {"mode": "before_after", "metadata": run_meta, **report}
        md_text = format_markdown_summary(report, method_name=args.method_name)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text + "\n")

    print(md_text)
    print(f"\nSaved full JSON metrics -> {out_path}")


if __name__ == "__main__":
    main()
