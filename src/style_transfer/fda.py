"""Fourier Domain Adaptation (FDA: Yang & Soatto, CVPR 2020) fast baseline (TV4).

Swaps the low-frequency amplitude spectrum of a synthetic image (VKITTI2 / SHIFT)
with that of a target real-world image (BDD100K) while keeping 100% of the phase,
guaranteeing zero geometric distortion of bounding boxes and instance masks.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image


def fda_source_to_target_np(
    src_img: np.ndarray,
    trg_img: np.ndarray,
    beta: float = 0.01,
) -> np.ndarray:
    """Apply FDA in RGB uint8 space.

    Args:
        src_img: HxWx3 uint8 synthetic image.
        trg_img: HxWx3 uint8 real target image (will be resized to match src_img).
        beta: Low-frequency window fraction in (0, 0.5], typically 0.005 - 0.03.
    """
    if trg_img.shape[:2] != src_img.shape[:2]:
        trg_pil = Image.fromarray(trg_img).resize(
            (src_img.shape[1], src_img.shape[0]), Image.Resampling.BILINEAR
        )
        trg_img = np.asarray(trg_pil)

    src_f = src_img.astype(np.float32)
    trg_f = trg_img.astype(np.float32)

    fft_src = np.fft.fft2(src_f, axes=(0, 1))
    fft_trg = np.fft.fft2(trg_f, axes=(0, 1))

    amp_src, pha_src = np.abs(fft_src), np.angle(fft_src)
    amp_trg = np.abs(fft_trg)

    amp_src_shift = np.fft.fftshift(amp_src, axes=(0, 1))
    amp_trg_shift = np.fft.fftshift(amp_trg, axes=(0, 1))

    h, w, _ = src_img.shape
    b = max(1, int(np.floor(min(h, w) * beta)))
    cy, cx = h // 2, w // 2

    amp_src_shift[cy - b : cy + b + 1, cx - b : cx + b + 1, :] = amp_trg_shift[
        cy - b : cy + b + 1, cx - b : cx + b + 1, :
    ]
    amp_mutated = np.fft.ifftshift(amp_src_shift, axes=(0, 1))

    fft_mutated = amp_mutated * np.exp(1j * pha_src)
    transferred = np.real(np.fft.ifft2(fft_mutated, axes=(0, 1)))
    return np.clip(transferred, 0, 255).astype(np.uint8)


def run_fda_folder(
    sim_dir: str | Path,
    real_dir: str | Path,
    out_dir: str | Path,
    beta: float = 0.01,
    seed: int = 42,
) -> int:
    sim_paths = sorted(
        p for p in Path(sim_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    real_paths = sorted(
        p for p in Path(real_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not sim_paths or not real_paths:
        raise ValueError("Both --sim-dir and --real-dir must contain at least one image.")

    rng = random.Random(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for sp in sim_paths:
        rp = rng.choice(real_paths)
        src_np = np.asarray(Image.open(sp).convert("RGB"))
        trg_np = np.asarray(Image.open(rp).convert("RGB"))
        stylized = fda_source_to_target_np(src_np, trg_np, beta=beta)
        Image.fromarray(stylized).save(out_path / sp.name)

    return len(sim_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FDA Sim2Real style transfer baseline.")
    parser.add_argument("--sim-dir", required=True, help="Directory of source synthetic images.")
    parser.add_argument("--real-dir", required=True, help="Directory of target real BDD100K images.")
    parser.add_argument("--out-dir", required=True, help="Output directory (preserves exact filenames).")
    parser.add_argument("--beta", type=float, default=0.01, help="Low-frequency swap ratio.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    count = run_fda_folder(args.sim_dir, args.real_dir, args.out_dir, beta=args.beta, seed=args.seed)
    print(f"FDA stylized {count} images (beta={args.beta}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
