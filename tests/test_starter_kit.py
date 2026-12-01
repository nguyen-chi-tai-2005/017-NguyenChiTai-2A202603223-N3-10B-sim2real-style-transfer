"""End-to-end smoke tests for the Sim2Real Starter Kit (BDD100K 10-class standard)."""

from __future__ import annotations

import numpy as np

from src.data.taxonomy import (
    load_taxonomy_config,
    map_raw_objects_to_bdd100k,
    passes_min_size_rule,
)
from src.evaluation.consistency_gate import filter_corrupted_gt_annotations
from src.evaluation.evaluate_prelabel import compare_before_after, format_markdown_summary
from src.style_transfer.fda import fda_source_to_target_np
from src.style_transfer.instance_protect import blend_small_instances


def test_bdd100k_taxonomy_mapping() -> None:
    cfg = load_taxonomy_config("configs/taxonomy_bdd100k.yaml")
    raw_shift_objs = [
        {"category": "pedestrian", "bbox": [50.0, 120.0, 30.0, 70.0]},
        {"category": "rider", "bbox": [105.0, 160.0, 45.0, 75.0]},
        {"category": "motorcycle", "bbox": [100.0, 200.0, 60.0, 50.0]},
        {"category": "car", "bbox": [400.0, 220.0, 120.0, 80.0]},
    ]
    mapped = map_raw_objects_to_bdd100k(raw_shift_objs, "shift", cfg)
    cats = [obj["category_id"] for obj in mapped]
    assert cats == [0, 1, 6, 2], f"Expected BDD100K IDs [0, 1, 6, 2], got {cats}"
    assert passes_min_size_rule([0, 0, 12, 16], min_side_px=4.0) is True
    assert passes_min_size_rule([0, 0, 2, 16], min_side_px=4.0) is False


def test_fda_and_instance_protection_shapes() -> None:
    rng = np.random.default_rng(0)
    sim_img = rng.integers(0, 255, size=(128, 256, 3), dtype=np.uint8)
    real_img = rng.integers(0, 255, size=(180, 320, 3), dtype=np.uint8)

    fda_out = fda_source_to_target_np(sim_img, real_img, beta=0.02)
    assert fda_out.shape == sim_img.shape
    assert fda_out.dtype == np.uint8

    anns = [{"bbox": [20.0, 20.0, 16.0, 16.0], "category_id": 9}]  # Small traffic sign (ID=9)
    protected = blend_small_instances(sim_img, fda_out, anns, feather_px=0, small_instance_alpha=0.0)
    assert np.array_equal(protected[20:36, 20:36], sim_img[20:36, 20:36])


def test_delta_map_and_retention_rate_improvement() -> None:
    coco_gt = {
        "images": [{"id": 1, "file_name": "0001.png", "width": 1280, "height": 720}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [100.0, 100.0, 120.0, 80.0], "area": 9600.0},
            {"id": 2, "image_id": 1, "category_id": 9, "bbox": [500.0, 80.0, 24.0, 24.0], "area": 576.0},
        ],
    }
    # Before style transfer: misses small traffic sign (id=9) and adds a false positive car (id=2)
    preds_before = [
        {"image_id": 1, "category_id": 2, "bbox": [102.0, 102.0, 118.0, 78.0], "score": 0.85},
        {"image_id": 1, "category_id": 2, "bbox": [800.0, 300.0, 90.0, 60.0], "score": 0.65},
    ]
    # After style transfer: detects both car and small traffic sign accurately, no FP
    preds_after = [
        {"image_id": 1, "category_id": 2, "bbox": [101.0, 100.0, 119.0, 80.0], "score": 0.92},
        {"image_id": 1, "category_id": 9, "bbox": [501.0, 81.0, 23.0, 23.0], "score": 0.78},
    ]

    report = compare_before_after(coco_gt, preds_before, preds_after, retention_conf_thr=0.40)
    assert report["delta"]["delta_mAP_50"] > 0
    assert report["delta"]["delta_retention_rate_iou50_pct"] == 50.0  # 50% -> 100%
    md = format_markdown_summary(report, "FDA Pilot")
    assert "FDA Pilot" in md

    filtered_gt, gate_stats = filter_corrupted_gt_annotations(coco_gt, preds_after, min_consistency_iou=0.6)
    assert gate_stats["label_preservation_rate_pct"] == 100.0
    assert len(filtered_gt["annotations"]) == 2
