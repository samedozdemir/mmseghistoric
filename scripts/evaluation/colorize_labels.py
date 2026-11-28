#!/usr/bin/env python3
"""Colorize single-channel class-index PNG label or prediction masks to RGB."""

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

PALETTES: Dict[int, List[Tuple[int, Tuple[int, int, int]]]] = {
    2: [
        (0, (0, 255, 128)),    # ground
        (1, (255, 128, 0)),    # non-ground / above-ground
    ],
    3: [
        (0, (0, 255, 128)),    # ground
        (1, (0, 128, 0)),      # vegetation
        (2, (255, 0, 0)),      # building
    ],
    5: [
        (0, (255, 0, 0)),      # building
        (1, (0, 128, 0)),      # vegetation
        (2, (255, 128, 0)),    # farmland
        (3, (0, 0, 128)),      # road
        (4, (0, 255, 128)),    # ground
    ],
}


def colorize_mask(
    mask: np.ndarray,
    num_classes: int,
    gt_mask: np.ndarray = None,
    ignore_index: int = 255,
) -> Image.Image:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for tag, color in PALETTES[num_classes]:
        sel = mask == tag
        if gt_mask is not None:
            sel = np.logical_and(sel, gt_mask != ignore_index)
        rgb[sel] = color
    return Image.fromarray(rgb)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert single-channel class-ID PNG masks to RGB color visualizations.'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Directory containing single-channel class-ID PNG masks.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Directory to save colorized RGB PNG images.',
    )
    parser.add_argument(
        '--num-classes',
        type=int,
        choices=[2, 3, 5],
        required=True,
        help='Class granularity level (2, 3, or 5).',
    )
    parser.add_argument(
        '--gt-dir',
        type=str,
        default=None,
        help='Optional ground-truth directory to mask out ignore_index=255 pixels.',
    )
    parser.add_argument(
        '--ignore-index',
        type=int,
        default=255,
        help='Ignore label value (default: 255).',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    png_files = sorted(
        f for f in os.listdir(args.input_dir) if f.lower().endswith('.png')
    )

    for filename in tqdm(png_files, desc='Colorizing masks'):
        mask = np.array(Image.open(os.path.join(args.input_dir, filename)))
        gt_mask = None
        if args.gt_dir:
            gt_path = os.path.join(args.gt_dir, filename)
            if os.path.exists(gt_path):
                gt_mask = np.array(Image.open(gt_path))
        rgb_img = colorize_mask(
            mask, args.num_classes, gt_mask=gt_mask, ignore_index=args.ignore_index
        )
        rgb_img.save(os.path.join(args.output_dir, filename))


if __name__ == '__main__':
    main()
