"""Quick inference test for MangaNet — load checkpoint, run on image, save result."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from model import (MangaNetV3, MangaNetV4, MangaNetV5, MangaNetV6,
                   MangaNetV7, MangaNetV7Mini)


def load_and_preprocess(path: str, size: int = 0) -> tuple[torch.Tensor, tuple[int, int]]:
    img = cv2.imread(path)
    if img is None:
        print(f"Cannot load: {path}")
        sys.exit(1)
    orig_hw = img.shape[:2]
    if size > 0:
        # Fixed square size
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    else:
        # Native resolution, round to multiple of 8 (3 MaxPool2d layers)
        h, w = img.shape[:2]
        w8 = (w // 8) * 8
        h8 = (h // 8) * 8
        if w8 < 8: w8 = 8
        if h8 < 8: h8 = 8
        if (w8, h8) != (w, h):
            img = cv2.resize(img, (w8, h8), interpolation=cv2.INTER_LANCZOS4)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return t.unsqueeze(0), orig_hw


def tensor_to_image(t: torch.Tensor) -> np.ndarray:
    arr = t.squeeze(0).detach().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="MangaNet inference")
    parser.add_argument("image", help="Input image path")
    parser.add_argument("--model", default="models/manga.pt", help="Model checkpoint")
    parser.add_argument("--output", "-o", default="/tmp/manga_infer.png", help="Output path")
    parser.add_argument("--size", type=int, default=0, help="Processing size (0=native resolution)")
    parser.add_argument("--model-type",
                        choices=["manga-v3", "manga-v4", "manga-v5", "manga-v6",
                                 "manga-v7", "manga-v7-mini"],
                        default="manga-v7", help="Model architecture")
    parser.add_argument("--compare", action="store_true", help="Side-by-side input|output")
    parser.add_argument("--user-delta", default=None,
                        help="V6/V7 only: load a user-style delta checkpoint and use idx=8")
    parser.add_argument("--style-idx", type=int, default=None,
                        help="V6/V7 only: force a specific style_idx (0-7 base, 8 if user-delta)")
    args = parser.parse_args()

    if args.model_type == "manga-v7-mini":
        model = MangaNetV7Mini()
    elif args.model_type == "manga-v7":
        model = MangaNetV7()
    elif args.model_type == "manga-v6":
        model = MangaNetV6()
    elif args.model_type == "manga-v5":
        model = MangaNetV5()
    elif args.model_type == "manga-v4":
        model = MangaNetV4()
    else:
        model = MangaNetV3()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    if isinstance(model, (MangaNetV6, MangaNetV7)):
        ckpt = MangaNetV6.remap_v5_keys(ckpt)
    if isinstance(model, MangaNetV7):
        ckpt = MangaNetV7.remap_v6_keys(ckpt)
    model.load_state_dict(ckpt, strict=False)
    if args.user_delta and isinstance(model, (MangaNetV6, MangaNetV7)):
        model.enable_user_style()
        delta = torch.load(args.user_delta, map_location="cpu", weights_only=True)
        model.load_state_dict(delta, strict=False)
        print(f"Loaded user delta: {args.user_delta}")
    model.eval()
    print(f"Loaded {args.model} ({args.model_type})")

    inp, orig_hw = load_and_preprocess(args.image, args.size)
    decomposed = True  # V3/V4 always have decomposed head

    with torch.no_grad():
        if isinstance(model, (MangaNetV6, MangaNetV7, MangaNetV7Mini)):
            out, line_mask, tone_map = model(inp, style_idx=args.style_idx)
        elif decomposed:
            out, line_mask, tone_map = model(inp)
        else:
            out = model(inp)

    out_img = tensor_to_image(out)
    out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)

    if args.compare:
        inp_img = tensor_to_image(inp)
        inp_bgr = cv2.cvtColor(inp_img, cv2.COLOR_RGB2BGR)
        panels = [inp_bgr, out_bgr]
        if decomposed:
            line_img = (line_mask.squeeze().clamp(0, 1).numpy() * 255).astype(np.uint8)
            line_bgr = cv2.cvtColor(np.stack([line_img]*3, axis=-1), cv2.COLOR_RGB2BGR)
            tone_img = (tone_map.squeeze().clamp(0, 1).numpy() * 255).astype(np.uint8)
            tone_bgr = cv2.cvtColor(np.stack([tone_img]*3, axis=-1), cv2.COLOR_RGB2BGR)
            panels.extend([line_bgr, tone_bgr])
        result = np.hstack(panels)
    else:
        result = out_bgr

    cv2.imwrite(args.output, result)
    print(f"Saved: {args.output} ({result.shape[1]}x{result.shape[0]})")


if __name__ == "__main__":
    main()
