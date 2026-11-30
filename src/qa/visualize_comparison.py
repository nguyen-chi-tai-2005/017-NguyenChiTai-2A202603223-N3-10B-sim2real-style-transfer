"""3-Column Visual QA Comparison Tool for CVAT Audit & Report Figures (TV5).

Renders side-by-side panels:
  [Sim Original + Pre-labels] | [Stylized + Pre-labels] | [Ground Truth]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.data.taxonomy import UNIFIED_CLASSES


def _draw_boxes(
    rgb: np.ndarray,
    boxes: list[dict[str, Any]],
    color: tuple[int, int, int],
    title: str,
) -> np.ndarray:
    canvas = rgb.copy()
    for b in boxes:
        x, y, w, h = [int(round(v)) for v in b["bbox"]]
        cid = int(b["category_id"])
        cls_name = UNIFIED_CLASSES.get(cid, str(cid))
        score_str = f" {b['score']:.2f}" if "score" in b else ""
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            canvas,
            f"{cls_name}{score_str}",
            (x, max(16, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        canvas, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
    )
    return canvas


def render_comparison_panels(
    sim_dir: str | Path,
    stylized_dir: str | Path,
    coco_gt_path: str | Path,
    pred_before_path: str | Path,
    pred_after_path: str | Path,
    out_dir: str | Path,
    max_samples: int = 20,
    conf_thr: float = 0.40,
) -> int:
    with open(coco_gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    with open(pred_before_path, "r", encoding="utf-8") as f:
        p_before = json.load(f)
    with open(pred_after_path, "r", encoding="utf-8") as f:
        p_after = json.load(f)

    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    for a in gt["annotations"]:
        gt_by_img.setdefault(int(a["image_id"]), []).append(a)

    pb_by_img: dict[int, list[dict[str, Any]]] = {}
    for p in p_before:
        if float(p.get("score", 1.0)) >= conf_thr:
            pb_by_img.setdefault(int(p["image_id"]), []).append(p)

    pa_by_img: dict[int, list[dict[str, Any]]] = {}
    for p in p_after:
        if float(p.get("score", 1.0)) >= conf_thr:
            pa_by_img.setdefault(int(p["image_id"]), []).append(p)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rendered = 0

    for img_info in gt["images"][:max_samples]:
        img_id = int(img_info["id"])
        fname = img_info["file_name"]
        sp = Path(sim_dir) / fname
        tp = Path(stylized_dir) / fname
        if not (sp.exists() and tp.exists()):
            continue

        sim_np = np.asarray(Image.open(sp).convert("RGB"))
        sty_np = np.asarray(Image.open(tp).convert("RGB"))
        if sty_np.shape != sim_np.shape:
            sty_np = cv2.resize(sty_np, (sim_np.shape[1], sim_np.shape[0]))

        col1 = _draw_boxes(sim_np, pb_by_img.get(img_id, []), (255, 140, 0), "1. Raw Sim + Pre-label")
        col2 = _draw_boxes(sty_np, pa_by_img.get(img_id, []), (50, 220, 100), "2. Stylized + Pre-label")
        col3 = _draw_boxes(sim_np, gt_by_img.get(img_id, []), (60, 160, 255), "3. Sim Ground Truth")

        grid = np.concatenate([col1, col2, col3], axis=1)
        Image.fromarray(grid).save(out_path / f"compare_{Path(fname).stem}.jpg", quality=92)
        rendered += 1

    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3-column pre-label QA comparison grids.")
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--stylized-dir", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred-before", required=True)
    parser.add_argument("--pred-after", required=True)
    parser.add_argument("--out-dir", default="outputs/visualizations")
    parser.add_argument("--max-samples", type=int, default=20)
    args = parser.parse_args()

    n = render_comparison_panels(
        args.sim_dir,
        args.stylized_dir,
        args.gt,
        args.pred_before,
        args.pred_after,
        args.out_dir,
        max_samples=args.max_samples,
    )
    print(f"Rendered {n} comparison grids -> {args.out_dir}")


if __name__ == "__main__":
    main()
