"""Structure-Guided Diffusion img2img + ControlNet Sim2Real Pipeline (Lead 2).

Supports Stable Diffusion img2img + Depth/Canny ControlNet conditioning (plus optional LoRA
trained on BDD100K) and integrates Instance-Protected Blending for small objects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.style_transfer.instance_protect import blend_small_instances

DEFAULT_PROMPT = (
    "dashcam photograph of urban street driving scene, realistic asphalt texture, "
    "natural daylight, automotive camera sensor, sharp vehicles and traffic signs, BDD100K style"
)
DEFAULT_NEG_PROMPT = (
    "cartoon, CGI, video game, 3d render, blurry, deformed cars, distorted traffic signs, artifacts"
)


def extract_canny_condition(rgb_np: np.ndarray, low: int = 80, high: int = 180) -> Image.Image:
    edges = cv2.Canny(rgb_np, low, high)
    edges_3ch = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(edges_3ch)


def run_controlnet_img2img_batch(
    sim_dir: str | Path,
    out_dir: str | Path,
    coco_gt_path: str | Path | None = None,
    sd_model_id: str = "runwayml/stable-diffusion-v1-5",
    controlnet_id: str = "lllyasviel/sd-controlnet-canny",
    lora_weights: str | None = None,
    strength: float = 0.40,
    controlnet_scale: float = 0.85,
    steps: int = 20,
    protect_small: bool = True,
    device: str = "cuda",
) -> None:
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, UniPCMultistepScheduler

    dtype = torch.float16 if device == "cuda" else torch.float32
    controlnet = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        sd_model_id,
        controlnet=controlnet,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    if lora_weights:
        pipe.load_lora_weights(lora_weights)

    anns_by_filename: dict[str, list[dict[str, Any]]] = {}
    if coco_gt_path:
        with open(coco_gt_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
        id_to_name = {img["id"]: img["file_name"] for img in coco["images"]}
        for ann in coco["annotations"]:
            fname = id_to_name.get(ann["image_id"])
            if fname:
                anns_by_filename.setdefault(fname, []).append(ann)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sim_files = sorted(
        p for p in Path(sim_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for img_path in sim_files:
        orig_pil = Image.open(img_path).convert("RGB")
        orig_np = np.asarray(orig_pil)
        cond_pil = extract_canny_condition(orig_np)

        result_pil = pipe(
            prompt=DEFAULT_PROMPT,
            negative_prompt=DEFAULT_NEG_PROMPT,
            image=orig_pil,
            control_image=cond_pil,
            strength=strength,
            controlnet_conditioning_scale=controlnet_scale,
            num_inference_steps=steps,
        ).images[0]

        stylized_np = np.asarray(result_pil.resize(orig_pil.size, Image.Resampling.LANCZOS))
        if protect_small and img_path.name in anns_by_filename:
            stylized_np = blend_small_instances(
                orig_np, stylized_np, anns_by_filename[img_path.name]
            )
        Image.fromarray(stylized_np).save(out_path / img_path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ControlNet + SD img2img Sim2Real translation.")
    parser.add_argument("--sim-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--coco-gt", default=None, help="Optional Sim COCO GT JSON to protect small objects.")
    parser.add_argument("--strength", type=float, default=0.40, help="Denoising strength t0 in (0, 1).")
    parser.add_argument("--lora-weights", default=None, help="Optional BDD100K LoRA checkpoint.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_controlnet_img2img_batch(
        sim_dir=args.sim_dir,
        out_dir=args.out_dir,
        coco_gt_path=args.coco_gt,
        lora_weights=args.lora_weights,
        strength=args.strength,
        device=args.device,
    )


if __name__ == "__main__":
    main()
