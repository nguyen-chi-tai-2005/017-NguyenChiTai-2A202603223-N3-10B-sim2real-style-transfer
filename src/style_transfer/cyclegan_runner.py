"""Unpaired CycleGAN / CUT folder organizer & runner helper (TV4)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def prepare_unpaired_folder(
    sim_train_dir: str | Path,
    real_train_dir: str | Path,
    sim_test_dir: str | Path,
    output_root: str | Path,
) -> Path:
    """Create standard CycleGAN/CUT dataroot layout: trainA, trainB, testA."""
    root = Path(output_root)
    for sub, src in [
        ("trainA", sim_train_dir),
        ("trainB", real_train_dir),
        ("testA", sim_test_dir),
    ]:
        dst = root / sub
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(Path(src).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                target_link = dst / p.name
                if not target_link.exists():
                    shutil.copy2(p, target_link)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CycleGAN/CUT dataroot (trainA=Sim, trainB=BDD100K).")
    parser.add_argument("--sim-train", required=True)
    parser.add_argument("--real-train", required=True)
    parser.add_argument("--sim-test", required=True)
    parser.add_argument("--dataroot", default="data/processed/cyclegan_sim2bdd")
    args = parser.parse_args()

    root = prepare_unpaired_folder(args.sim_train, args.real_train, args.sim_test, args.dataroot)
    print(f"Prepared CycleGAN/CUT dataset at: {root}")
    print(
        "Example training command (pytorch-CycleGAN-and-pix2pix):\n"
        f"  python train.py --dataroot {root} --name sim2bdd_cyclegan --model cycle_gan "
        "--preprocess scale_width_and_crop --load_size 640 --crop_size 512"
    )


if __name__ == "__main__":
    main()
