#!/usr/bin/env python3
"""Synthesize hand-occlusion training samples (AICAS / BroadFPN style).

Overlays semi-transparent hand patches on item images at 30-70% occlusion ratios
to improve robustness for fridge single-camera scenarios.

Example:
  python3 tools/synth_hand_occlusion.py \
    --items_dir data/items --hands_dir data/hands \
    --out_dir data/synth_occluded --count 500
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def list_images(root: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)


def random_hand_patch(hand_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = hand_bgr.shape[:2]
    scale = min(target_w / max(w, 1), target_h / max(h, 1)) * random.uniform(0.55, 1.15)
    nw = max(24, int(w * scale))
    nh = max(24, int(h * scale))
    patch = cv2.resize(hand_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    if random.random() < 0.5:
        patch = cv2.flip(patch, 1)
    return patch


def overlay_hand(item_bgr: np.ndarray, hand_bgr: np.ndarray, occlusion: float) -> np.ndarray:
    out = item_bgr.copy()
    ih, iw = out.shape[:2]
    patch = random_hand_patch(hand_bgr, int(iw * 0.55), int(ih * 0.55))
    ph, pw = patch.shape[:2]
    if ph >= ih or pw >= iw:
        patch = cv2.resize(patch, (max(1, iw // 2), max(1, ih // 2)))
        ph, pw = patch.shape[:2]

    x = random.randint(0, max(0, iw - pw))
    y = random.randint(0, max(0, ih - ph))
    roi = out[y : y + ph, x : x + pw]

    alpha = float(np.clip(occlusion, 0.30, 0.70))
    blended = cv2.addWeighted(patch, alpha, roi, 1.0 - alpha, 0)
    out[y : y + ph, x : x + pw] = blended
    return out


def write_yolo_label(path: Path, class_id: int, cx: float, cy: float, w: float, h: float) -> None:
    path.write_text(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize hand-occluded fridge item images")
    parser.add_argument("--items_dir", type=Path, required=True, help="Item/background images")
    parser.add_argument("--hands_dir", type=Path, required=True, help="Hand crop images")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output image directory")
    parser.add_argument("--labels_dir", type=Path, default=None, help="Optional YOLO labels out dir")
    parser.add_argument("--class_id", type=int, default=0, help="YOLO class id for item")
    parser.add_argument("--count", type=int, default=200, help="Number of synthetic images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    items = list_images(args.items_dir)
    hands = list_images(args.hands_dir)
    if not items:
        raise SystemExit(f"No item images under {args.items_dir}")
    if not hands:
        raise SystemExit(f"No hand images under {args.hands_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.labels_dir:
        args.labels_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        item_path = random.choice(items)
        hand_path = random.choice(hands)
        item = cv2.imread(str(item_path))
        hand = cv2.imread(str(hand_path))
        if item is None or hand is None:
            continue

        occ = random.uniform(0.30, 0.70)
        synth = overlay_hand(item, hand, occ)
        out_name = f"synth_{i:05d}_{item_path.stem}.jpg"
        out_path = args.out_dir / out_name
        cv2.imwrite(str(out_path), synth)

        if args.labels_dir:
            # Full-frame pseudo label (item still centered); refine with real labels if available.
            write_yolo_label(args.labels_dir / f"{out_path.stem}.txt", args.class_id, 0.5, 0.5, 0.4, 0.4)

    print(f"[synth_hand_occlusion] wrote {args.count} images -> {args.out_dir}")


if __name__ == "__main__":
    main()
