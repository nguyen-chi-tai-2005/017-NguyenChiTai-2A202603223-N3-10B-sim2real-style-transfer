"""Comprehensive unit & CLI integration tests for Lead 1 Pre-labeling & Evaluation Pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from src.evaluation.config import (
    filter_coco_by_manifest,
    load_experiment_config,
    load_manifest_entries,
)
from src.evaluation.consistency_gate import filter_corrupted_gt_annotations
from src.evaluation.evaluate_prelabel import (
    compare_before_after,
    evaluate_predictions,
    format_baseline_markdown_summary,
    format_markdown_summary,
)
from src.prelabeling.run_prelabeler import (
    get_class_coverage_summary,
    reclassify_coco_riders,
    run_yolo_prelabeler,
)


def test_experiment_config_and_manifest_filtering(tmp_path: Path) -> None:
    cfg = load_experiment_config("configs/experiment.yaml")
    assert cfg["prelabeling"]["detector_weights"] == "yolov8m.pt"
    assert cfg["evaluation"]["retention_conf_threshold"] == 0.40

    manifest_txt = tmp_path / "val_split.txt"
    manifest_txt.write_text("# Locked split\n0002.png\n", encoding="utf-8")
    entries = load_manifest_entries(manifest_txt)
    assert entries == {"0002.png"}

    coco_gt = {
        "images": [
            {"id": 1, "file_name": "0001.png", "width": 640, "height": 360},
            {"id": 2, "file_name": "0002.png", "width": 640, "height": 360},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 2, "bbox": [10.0, 10.0, 50.0, 40.0]},
            {"id": 11, "image_id": 2, "category_id": 0, "bbox": [20.0, 20.0, 30.0, 60.0]},
        ],
    }
    filtered = filter_coco_by_manifest(coco_gt, entries)
    assert len(filtered["images"]) == 1
    assert filtered["images"][0]["id"] == 2
    assert [a["id"] for a in filtered["annotations"]] == [11]


def test_rider_heuristic_and_prelabeler_metadata(tmp_path: Path) -> None:
    # Person on motorcycle -> upgraded to rider (1); standalone pedestrian stays pedestrian (0)
    raw_preds = [
        {"image_id": 1, "category_id": 6, "bbox": [100.0, 140.0, 60.0, 50.0], "score": 0.90},  # motorcycle
        {"image_id": 1, "category_id": 0, "bbox": [108.0, 100.0, 44.0, 75.0], "score": 0.88},  # mounted person
        {"image_id": 1, "category_id": 0, "bbox": [350.0, 110.0, 30.0, 70.0], "score": 0.85},  # sidewalk pedestrian
    ]
    reclassified = reclassify_coco_riders(raw_preds)
    assert [p["category_id"] for p in reclassified] == [6, 1, 0]

    cov_coco = get_class_coverage_summary(is_bdd10_weights=False, infer_rider_heuristic=True)
    assert cov_coco["rider"]["status"] == "heuristic"
    assert cov_coco["traffic sign"]["status"] == "partial"

    cov_bdd = get_class_coverage_summary(is_bdd10_weights=True)
    assert all(v["status"] == "native" for v in cov_bdd.values())

    # Test deterministic pre-labeler runner with 1 present image and 1 missing image
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    Image.new("RGB", (640, 360), color=(120, 120, 120)).save(img_dir / "0001.png")

    gt_path = tmp_path / "gt.json"
    gt_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "0001.png", "width": 640, "height": 360},
                    {"id": 2, "file_name": "missing_0002.png", "width": 640, "height": 360},
                ],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    def fake_yolo(_img_p: Path) -> list[tuple[list[float], float, int]]:
        return [
            ([100.0, 140.0, 160.0, 190.0], 0.91, 3),  # COCO motorcycle (3) -> BDD 6
            ([108.0, 100.0, 152.0, 175.0], 0.87, 0),  # COCO person (0) -> upgraded to BDD rider (1)
            ([20.0, 20.0, 80.0, 60.0], 0.95, 2),      # COCO car (2) -> BDD 2
        ]

    out_pred = tmp_path / "preds.json"
    preds = run_yolo_prelabeler(
        image_dir=img_dir,
        coco_gt_path=gt_path,
        output_pred_json=out_pred,
        conf=0.25,
        detector_fn=fake_yolo,
    )
    assert len(preds) == 3
    assert [p["category_id"] for p in preds] == [6, 1, 2]

    meta_path = out_pred.with_suffix(".meta.json")
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["num_target_images"] == 2
    assert meta["num_processed_images"] == 1
    assert meta["missing_images"] == ["missing_0002.png"]
    assert meta["predictions_per_class"]["rider"] == 1


def test_evaluation_edge_cases_and_10class_na_reporting() -> None:
    coco_gt = {
        "images": [{"id": 1, "file_name": "0001.png", "width": 1280, "height": 720}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [100.0, 100.0, 100.0, 80.0], "area": 8000.0},
        ],
    }

    # Case 1: Empty predictions
    empty_res = evaluate_predictions(coco_gt, [])
    assert empty_res["mAP_50_95"] == 0.0
    assert empty_res["retention"]["iou_50"]["retention_rate_pct"] == 0.0
    assert empty_res["retention"]["iou_50"]["retained_gt_recall_pct"] == 0.0
    assert empty_res["num_active_gt_classes"] == 1
    assert len(empty_res["missing_gt_classes"]) == 9
    assert empty_res["per_class_details"]["pedestrian"]["AP_50"] is None
    assert empty_res["per_class_details"]["car"]["AP_50"] == 0.0

    # Case 2: Wrong class / non-overlapping false positive
    wrong_preds = [{"image_id": 1, "category_id": 2, "bbox": [500.0, 500.0, 80.0, 60.0], "score": 0.90}]
    wrong_res = evaluate_predictions(coco_gt, wrong_preds)
    assert wrong_res["mAP_50_95"] == 0.0
    assert wrong_res["retention"]["iou_50"]["false_positives_above_conf"] == 1
    assert wrong_res["retention"]["iou_50"]["missed_gt_count"] == 1

    # Case 3: Exact match
    exact_preds = [{"image_id": 1, "category_id": 2, "bbox": [100.0, 100.0, 100.0, 80.0], "score": 0.95}]
    exact_res = evaluate_predictions(coco_gt, exact_preds)
    assert exact_res["mAP_50_95"] == 100.0
    assert exact_res["retention"]["iou_50"]["retention_rate_pct"] == 100.0
    assert exact_res["retention"]["iou_50"]["f1_pct"] == 100.0

    base_md = format_baseline_markdown_summary(exact_res, "Day-3 Baseline")
    assert "`pedestrian` | 0 | 0 | N/A | N/A" in base_md

    comp = compare_before_after(coco_gt, wrong_preds, exact_preds)
    comp_md = format_markdown_summary(comp, "ControlNet Pilot")
    assert "+100.00" in comp_md


def test_consistency_gate_semantic_check_and_cli(tmp_path: Path) -> None:
    coco_gt = {
        "images": [{"id": 1, "file_name": "0001.png", "width": 1280, "height": 720}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 9, "bbox": [200.0, 80.0, 28.0, 28.0]},  # traffic sign
        ],
    }
    # Stylized image warped sign into a traffic light (category_id=8) at exact same coordinates
    mutated_preds = [
        {"image_id": 1, "category_id": 8, "bbox": [200.0, 80.0, 28.0, 28.0], "score": 0.85},
    ]

    _, strict_stats = filter_corrupted_gt_annotations(coco_gt, mutated_preds, require_same_class=True)
    assert strict_stats["label_preservation_rate_pct"] == 0.0
    assert strict_stats["dropped_hallucinated_gt"] == 1

    _, agnostic_stats = filter_corrupted_gt_annotations(coco_gt, mutated_preds, require_same_class=False)
    assert agnostic_stats["label_preservation_rate_pct"] == 100.0

    # Verify CLI baseline-only mode of evaluate_prelabel.py
    gt_file = tmp_path / "gt.json"
    pred_file = tmp_path / "pred_before.json"
    out_json = tmp_path / "baseline_metrics.json"
    gt_file.write_text(json.dumps(coco_gt), encoding="utf-8")
    pred_file.write_text(
        json.dumps([{"image_id": 1, "category_id": 9, "bbox": [200.0, 80.0, 28.0, 28.0], "score": 0.88}]),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluation.evaluate_prelabel",
            "--gt",
            str(gt_file),
            "--pred-before",
            str(pred_file),
            "--method-name",
            "Sim Raw Lock",
            "--out-json",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Sim Raw Lock" in proc.stdout
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["mode"] == "baseline_only"
    assert saved["baseline"]["mAP_50_95"] == 100.0
