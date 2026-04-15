"""Quick inference test for MangaNet — load checkpoint, run on image, save result."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from model import MangaNet, MangaNetV2, MangaNetV3, MangaNetV4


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
    parser.add_argument("--model-type", choices=["manga", "manga-v2", "manga-v3", "manga-v4"],
                        default="manga", help="Model architecture")
    parser.add_argument("--compare", action="store_true", help="Side-by-side input|output")
    args = parser.parse_args()

    if args.model_type == "manga-v4":
        model = MangaNetV4()
    elif args.model_type == "manga-v3":
        model = MangaNetV3()
    elif args.model_type == "manga-v2":
        model = MangaNetV2()
    else:
        model = MangaNet()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()
    print(f"Loaded {args.model} ({args.model_type})")

    inp, orig_hw = load_and_preprocess(args.image, args.size)
    decomposed = args.model_type in ("manga-v2", "manga-v3", "manga-v4")

    with torch.no_grad():
        if decomposed:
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
