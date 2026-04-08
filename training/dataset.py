"""Datasets for Lumina training."""

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from model import N_GLYPHS

# Sobel kernel for edge_loss computation
def _sobel_edges(img: np.ndarray) -> np.ndarray:
    """Compute Sobel edge magnitude. Input: RGB uint8 HWC. Output: float32 HW."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


class LuminaDataset(Dataset):
    """
    Loads paired data: original images and their styled SVG-rasterized outputs.

    Directory structure expected:
        root/
            inputs/          — source images (128×128 PNG)
            ascii/           — styled outputs per style
            mosaic/
            stipple/
            hatching/
            contour/
            voronoi/

    Each styled dir contains files with matching names to inputs/.
    """

    def __init__(self, root: str, style: str, size: int = 128):
        self.root = Path(root)
        self.style = style
        self.size = size

        self.input_dir = self.root / "inputs"
        self.style_dir = self.root / style

        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input dir not found: {self.input_dir}")
        if not self.style_dir.exists():
            raise FileNotFoundError(f"Style dir not found: {self.style_dir}")

        self.filenames = sorted([
            f for f in os.listdir(self.input_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

        # Filter to only files that exist in both dirs
        self.filenames = [
            f for f in self.filenames
            if (self.style_dir / f).exists()
        ]

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        fname = self.filenames[idx]

        inp = self._load_image(self.input_dir / fname)
        tgt = self._load_image(self.style_dir / fname)

        return inp, tgt

    def _load_image(self, path: Path) -> torch.Tensor:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Cannot load image: {path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)

        # HWC uint8 → CHW float [0, 1]
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return t


def _select_glyph_index(brightness: int, edge_strength: float, orientation: float) -> int:
    """Replicate ascii.cpp select_glyph() for extended charset.

    Charset layout (32 glyphs):
      [0]     space        — empty
      [1-3]   . ' `        — SPARSE
      [4-11]  * + = ~ ^ : ; , — LIGHT
      [12-19] $ X 0 O 8 Q D Z — MEDIUM
      [20-27] @ # % & W M B N — DENSE
      [28-31] ─ │ / \\      — DIRECTIONAL
    """
    if brightness < 15:
        return 0  # space

    # Strong edge → directional glyph
    if edge_strength > 100:
        angle = orientation % np.pi
        if angle < 0:
            angle += np.pi
        deg = angle * 180.0 / np.pi
        if deg < 22.5 or deg >= 157.5:
            return 28  # ─ horizontal
        elif deg < 67.5:
            return 30  # / diagonal forward
        elif deg < 112.5:
            return 29  # │ vertical
        else:
            return 31  # \ diagonal backward

    # Density tiers (inverted: bright pixel → dense glyph on dark bg)
    inv = 255 - int(brightness)
    if inv < 32:
        sub = min(3, inv * 4 // 32)
        # SPARSE: sub 0→'.', 1→"'", 2→'`', 3→' '
        if sub == 3:
            return 0  # space
        return 1 + sub  # indices 1-3
    elif inv < 100:
        sub = min(7, (inv - 32) * 8 // 68)
        return 4 + sub  # indices 4-11 (LIGHT)
    elif inv < 180:
        sub = min(7, (inv - 100) * 8 // 80)
        return 12 + sub  # indices 12-19 (MEDIUM)
    else:
        sub = min(7, (inv - 180) * 8 // 76)
        return 20 + sub  # indices 20-27 (DENSE)


class CharGridDataset(Dataset):
    """
    Self-supervised dataset for CharGridNet.

    Targets replicate the algorithmic ASCII generator (ascii.cpp select_glyph):
    - Sobel edge detection for orientation and strength
    - 4 density tiers (sparse/light/medium/dense) based on inverted brightness
    - Directional glyphs (─│/\\) on strong edges
    - Color from mean block RGB

    Returns (input_tensor, glyph_grid, color_grid, orient_grid).
    """

    def __init__(self, image_dir: str, size: int = 128, n_glyphs: int = N_GLYPHS,
                 augment: bool = False):
        self.image_dir = Path(image_dir)
        self.size = size
        self.grid_size = size // 4
        self.n_glyphs = n_glyphs
        self.augment = augment

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {self.image_dir}")

        self.filenames = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
        ])

        if not self.filenames:
            raise RuntimeError(f"No images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.filenames)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        """Random augmentations applied BEFORE resize to target size."""
        h, w = img.shape[:2]

        # Random horizontal flip (50%)
        if np.random.random() < 0.5:
            img = img[:, ::-1].copy()

        # Random crop (80-100% of image) then resize back
        scale = np.random.uniform(0.8, 1.0)
        crop_h, crop_w = int(h * scale), int(w * scale)
        y0 = np.random.randint(0, h - crop_h + 1)
        x0 = np.random.randint(0, w - crop_w + 1)
        img = img[y0:y0+crop_h, x0:x0+crop_w]

        # Random brightness/contrast
        alpha = np.random.uniform(0.8, 1.2)  # contrast
        beta = np.random.randint(-20, 21)     # brightness
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Random hue shift (small)
        if np.random.random() < 0.3:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + np.random.randint(-10, 11)) % 180
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        return img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        path = self.image_dir / self.filenames[idx]

        img = cv2.imread(str(path))
        if img is None:
            dummy_img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
            img = dummy_img
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.augment:
            img = self._augment(img)

        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)

        # Input tensor: CHW float [0,1]
        input_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        # Compute Sobel edges on grayscale for glyph selection
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        # Build targets from 4x4 blocks
        gs = self.grid_size
        glyph_grid = torch.zeros(gs, gs, dtype=torch.long)
        color_grid = torch.zeros(3, gs, gs)
        orient_grid = torch.zeros(1, gs, gs)

        for by in range(gs):
            for bx in range(gs):
                y0, x0 = by * 4, bx * 4
                block = img[y0:y0+4, x0:x0+4]  # HWC uint8

                # Block brightness (grayscale mean)
                brightness = int(gray[y0:y0+4, x0:x0+4].mean())

                # Block edge strength and orientation from Sobel
                block_gx = gx[y0:y0+4, x0:x0+4].mean()
                block_gy = gy[y0:y0+4, x0:x0+4].mean()
                edge_strength = float(np.sqrt(block_gx**2 + block_gy**2))
                orientation = float(np.arctan2(block_gy, block_gx))

                # Glyph: replicate ascii.cpp select_glyph(extended)
                glyph_grid[by, bx] = _select_glyph_index(
                    brightness, edge_strength, orientation)

                # Color: mean RGB normalized
                color_grid[0, by, bx] = block[:, :, 0].mean() / 255.0
                color_grid[1, by, bx] = block[:, :, 1].mean() / 255.0
                color_grid[2, by, bx] = block[:, :, 2].mean() / 255.0

                # Orientation: atan2 normalized to [-1, 1] (= angle / pi)
                orient_grid[0, by, bx] = orientation / np.pi

        return input_t, glyph_grid, color_grid, orient_grid


class PixelArtDataset(Dataset):
    """
    Dataset for PixelArtNet using C++-generated targets.

    Expects pre-generated data from `generate_data.py --styles pixelart`:
        root/
            inputs/    — source images (NxN PNG)
            pixelart/  — C++-generated pixelart outputs (rasterized SVGs)

    Targets extracted from the C++ output:
    - color_fine   (3, H/4, W/4)   — mean RGB of each 4x4 block of styled output
    - color_mid    (3, H/8, W/8)   — mean RGB of each 8x8 block of styled output
    - color_coarse (3, H/16, W/16) — mean RGB of each 16x16 block of styled output
    - detail       (1, H/4, W/4)   — edge density + color variance from INPUT image

    Returns (input_tensor, color_fine, color_mid, color_coarse, detail).
    """

    def __init__(self, root: str, size: int = 256, augment: bool = False):
        self.root = Path(root)
        self.size = size
        self.augment = augment

        if size % 16 != 0:
            raise ValueError(f"Size must be divisible by 16, got {size}")

        self.input_dir = self.root / "inputs"
        self.style_dir = self.root / "pixelart"

        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input dir not found: {self.input_dir}")
        if not self.style_dir.exists():
            raise FileNotFoundError(
                f"Pixelart dir not found: {self.style_dir}. "
                "Run generate_data.py --styles pixelart first.")

        self.filenames = sorted([
            f for f in os.listdir(self.input_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
               and (self.style_dir / f).exists()
        ])

        if not self.filenames:
            raise RuntimeError(f"No paired images found in {self.root}")

    def __len__(self) -> int:
        return len(self.filenames)

    def _augment_pair(self, inp: np.ndarray, tgt: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Apply identical spatial augmentations to input and target."""
        h, w = inp.shape[:2]

        # Random horizontal flip
        if np.random.random() < 0.5:
            inp = inp[:, ::-1].copy()
            tgt = tgt[:, ::-1].copy()

        # Random crop (80-100%)
        scale = np.random.uniform(0.8, 1.0)
        crop_h, crop_w = int(h * scale), int(w * scale)
        # Round to multiple of 16
        crop_h = max(16, (crop_h // 16) * 16)
        crop_w = max(16, (crop_w // 16) * 16)
        crop_h = min(crop_h, h)
        crop_w = min(crop_w, w)

        y0 = np.random.randint(0, h - crop_h + 1)
        x0 = np.random.randint(0, w - crop_w + 1)
        inp = inp[y0:y0+crop_h, x0:x0+crop_w]
        tgt = tgt[y0:y0+crop_h, x0:x0+crop_w]

        # Random brightness/contrast (input only — target stays clean)
        alpha = np.random.uniform(0.8, 1.2)
        beta = np.random.randint(-20, 21)
        inp = np.clip(inp.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return inp, tgt

    @staticmethod
    def _block_mean_colors(img: np.ndarray, block_size: int) -> np.ndarray:
        """Mean color for each block_size x block_size block.

        Returns float32 array (3, H/bs, W/bs) in [0, 1].
        """
        h, w = img.shape[:2]
        gh, gw = h // block_size, w // block_size
        # Reshape for efficient block averaging
        trimmed = img[:gh * block_size, :gw * block_size]
        blocks = trimmed.reshape(gh, block_size, gw, block_size, 3)
        means = blocks.mean(axis=(1, 3))  # (gh, gw, 3)
        return (means / 255.0).astype(np.float32).transpose(2, 0, 1)  # (3, gh, gw)

    @staticmethod
    def _compute_detail(img: np.ndarray, block_size: int = 4) -> np.ndarray:
        """Compute detail map from INPUT image.

        Uses edge density + color variance with Gaussian blur for smooth
        transitions and adaptive percentile normalization.

        Returns float32 array (1, H/4, W/4) in [0, 1].
        """
        h, w = img.shape[:2]
        gh, gw = h // block_size, w // block_size

        # Edge magnitude via Sobel
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(gx * gx + gy * gy)

        raw = np.zeros((gh, gw), dtype=np.float32)
        for by in range(gh):
            for bx in range(gw):
                y0, x0 = by * block_size, bx * block_size
                block = img[y0:y0+block_size, x0:x0+block_size].astype(np.float32)

                color_std = block.std(axis=(0, 1)).mean()
                edge_str = edge_mag[y0:y0+block_size, x0:x0+block_size].mean()

                raw[by, bx] = max(color_std, edge_str)

        # Gaussian blur for smooth transitions
        ksize = max(3, (min(gh, gw) // 8) | 1)  # odd kernel
        raw = cv2.GaussianBlur(raw, (ksize, ksize), 0)

        # Adaptive normalization: percentile-based instead of magic numbers
        p2 = np.percentile(raw, 2)
        p98 = np.percentile(raw, 98)
        if p98 - p2 > 1e-6:
            raw = (raw - p2) / (p98 - p2)
        else:
            raw = np.zeros_like(raw)

        return np.clip(raw, 0.0, 1.0).reshape(1, gh, gw).astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        fname = self.filenames[idx]

        # Load input
        inp = cv2.imread(str(self.input_dir / fname))
        if inp is None:
            inp = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        else:
            inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)

        # Load C++-generated pixelart target
        tgt = cv2.imread(str(self.style_dir / fname))
        if tgt is None:
            tgt = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        else:
            tgt = cv2.cvtColor(tgt, cv2.COLOR_BGR2RGB)

        if self.augment:
            inp, tgt = self._augment_pair(inp, tgt)

        inp = cv2.resize(inp, (self.size, self.size), interpolation=cv2.INTER_AREA)
        tgt = cv2.resize(tgt, (self.size, self.size), interpolation=cv2.INTER_AREA)

        input_t = torch.from_numpy(inp).permute(2, 0, 1).float() / 255.0

        # Multi-scale color targets from C++ styled output
        color_fine = torch.from_numpy(self._block_mean_colors(tgt, 4))
        color_mid = torch.from_numpy(self._block_mean_colors(tgt, 8))
        color_coarse = torch.from_numpy(self._block_mean_colors(tgt, 16))

        # Detail map from INPUT image (tells model where to focus)
        detail = torch.from_numpy(self._compute_detail(inp, 4))

        return input_t, color_fine, color_mid, color_coarse, detail


class MangaDataset(Dataset):
    """
    Dataset for MangaNet using pre-generated pseudo-pairs.

    Expects data from `prepare_manga_data.py`:
        root/
            inputs/   — degraded manga (pseudo-photos)
            manga/    — clean manga line art (targets)

    Also supports C++-generated targets from `generate_data.py --styles manga`.

    Returns (input_tensor, target_tensor, edge_map).
    Edge map is used for edge_loss: L1 on Sobel-edge maps of prediction vs target.
    """

    def __init__(self, root: str, size: int = 256, augment: bool = False):
        self.root = Path(root)
        self.size = size
        self.augment = augment

        self.input_dir = self.root / "inputs"
        self.style_dir = self.root / "manga"

        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input dir not found: {self.input_dir}")
        if not self.style_dir.exists():
            raise FileNotFoundError(
                f"Manga dir not found: {self.style_dir}. "
                "Run prepare_manga_data.py first.")

        self.filenames = sorted([
            f for f in os.listdir(self.input_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
               and (self.style_dir / f).exists()
        ])

        if not self.filenames:
            raise RuntimeError(f"No paired images found in {self.root}")

    def __len__(self) -> int:
        return len(self.filenames)

    def _augment_pair(self, inp: np.ndarray, tgt: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Apply identical spatial augmentations to input and target."""
        h, w = inp.shape[:2]

        # Horizontal flip (50%)
        if np.random.random() < 0.5:
            inp = inp[:, ::-1].copy()
            tgt = tgt[:, ::-1].copy()

        # Vertical flip (20%)
        if np.random.random() < 0.2:
            inp = inp[::-1, :].copy()
            tgt = tgt[::-1, :].copy()

        # Rotation: 90/180/270 (30%) or small angle ±15° (20%)
        r = np.random.random()
        if r < 0.3:
            k = np.random.choice([1, 2, 3])
            inp = np.rot90(inp, k).copy()
            tgt = np.rot90(tgt, k).copy()
            h, w = inp.shape[:2]
        elif r < 0.5:
            angle = np.random.uniform(-15, 15)
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            inp = cv2.warpAffine(inp, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            tgt = cv2.warpAffine(tgt, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Random crop (50-100% area for more variety)
        scale = np.random.uniform(0.5, 1.0)
        crop_h, crop_w = int(h * scale), int(w * scale)
        crop_h = max(16, (crop_h // 16) * 16)
        crop_w = max(16, (crop_w // 16) * 16)
        crop_h = min(crop_h, h)
        crop_w = min(crop_w, w)

        y0 = np.random.randint(0, h - crop_h + 1)
        x0 = np.random.randint(0, w - crop_w + 1)
        inp = inp[y0:y0+crop_h, x0:x0+crop_w]
        tgt = tgt[y0:y0+crop_h, x0:x0+crop_w]

        return inp, tgt

    @staticmethod
    def _overlay_scribble(img: np.ndarray) -> np.ndarray:
        """Draw random lines/circles over input to simulate dirty scans."""
        out = img.copy()
        h, w = out.shape[:2]
        n = np.random.randint(1, 5)
        for _ in range(n):
            kind = np.random.random()
            color = tuple(int(c) for c in np.random.randint(0, 256, 3))
            thickness = np.random.randint(1, 3)
            if kind < 0.4:
                # Random line
                pt1 = (np.random.randint(0, w), np.random.randint(0, h))
                pt2 = (np.random.randint(0, w), np.random.randint(0, h))
                cv2.line(out, pt1, pt2, color, thickness)
            elif kind < 0.7:
                # Random circle
                center = (np.random.randint(0, w), np.random.randint(0, h))
                radius = np.random.randint(3, max(4, min(h, w) // 8))
                cv2.circle(out, center, radius, color, thickness)
            else:
                # Random text
                text = np.random.choice(["scan", "p.", "vol", "#", "ch."])
                pos = (np.random.randint(0, max(1, w - 40)),
                       np.random.randint(15, h))
                scale = np.random.uniform(0.3, 0.8)
                cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                            scale, color, thickness)
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fname = self.filenames[idx]

        inp = cv2.imread(str(self.input_dir / fname))
        if inp is None:
            inp = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        else:
            inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)

        tgt = cv2.imread(str(self.style_dir / fname))
        if tgt is None:
            tgt = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        else:
            tgt = cv2.cvtColor(tgt, cv2.COLOR_BGR2RGB)

        if self.augment:
            inp, tgt = self._augment_pair(inp, tgt)

        inp = cv2.resize(inp, (self.size, self.size), interpolation=cv2.INTER_AREA)
        # Lanczos for manga targets — preserves thin lines better than INTER_AREA
        tgt = cv2.resize(tgt, (self.size, self.size), interpolation=cv2.INTER_LANCZOS4)

        if self.augment:
            # Contrast jitter — helps B&W separation
            if np.random.random() < 0.5:
                alpha = np.random.uniform(0.7, 1.3)
                beta = np.random.randint(-25, 26)
                inp = np.clip(inp.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            # RandomInvert input (10%) — forces model to learn structure, not colors
            if np.random.random() < 0.1:
                inp = 255 - inp
            # Overlay scribbles (15%) — simulate dirty scans, stamps, text
            if np.random.random() < 0.15:
                inp = self._overlay_scribble(inp)

        input_t = torch.from_numpy(inp).permute(2, 0, 1).float() / 255.0
        target_t = torch.from_numpy(tgt).permute(2, 0, 1).float() / 255.0

        # Edge map computed in train.py via _sobel_edges_batch (GPU/batch-parallel)
        # Pre-compute only for validation (no grad needed)
        edge_map = _sobel_edges(tgt)
        emax = edge_map.max()
        if emax > 1e-6:
            edge_map = edge_map / emax
        edge_t = torch.from_numpy(edge_map).unsqueeze(0).float()

        return input_t, target_t, edge_t


