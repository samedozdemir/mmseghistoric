#!/usr/bin/env python3
"""Remap 5-class semantic segmentation masks into 3-class and 2-class schemes.

Original 5-class label IDs (ignore index = 255):
    0: building
    1: vegetation
    2: farmland
    3: road
    4: ground

Target 3-class label IDs (ignore index = 255):
    0: ground      (ground + road + farmland)
    1: vegetation  (vegetation)
    2: building    (building)

Target 2-class label IDs (ignore index = 255):
    0: ground      (ground + road + farmland)
    1: non-ground  (building + vegetation)
"""

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

PALETTES: Dict[int, List[Tuple[int, Tuple[int, int, int]]]] = {
    3: [
        (255, (0, 0, 0)),
        (0, (0, 255, 128)),
        (1, (0, 128, 0)),
        (2, (255, 0, 0)),
    ],
    2: [
        (255, (0, 0, 0)),
        (0, (0, 255, 128)),
        (1, (255, 0, 0)),
    ],
}


def mask_to_rgb(mask: np.ndarray, num_classes: int) -> Image.Image:
    """Convert a single-channel class-index mask to an RGB visualization."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for tag, color in PALETTES[num_classes]:
        rgb[mask == tag] = color
    return Image.fromarray(rgb)


def remap_5_to_3(mask: np.ndarray) -> np.ndarray:
    """Aggregate 5-class mask to 3-class mask (ground, vegetation, building)."""
    remapped = mask.copy()
    remapped[remapped == 2] = 4  # farmland -> ground
    remapped[remapped == 3] = 4  # road -> ground
    remapped[remapped == 0] = 2  # building -> 2
    remapped[remapped == 4] = 0  # ground -> 0
    return remapped


def remap_5_to_2(mask: np.ndarray) -> np.ndarray:
    """Aggregate 5-class mask to binary mask (ground, non-ground)."""
    remapped = mask.copy()
    remapped[remapped == 2] = 4  # farmland -> ground
    remapped[remapped == 3] = 4  # road -> ground
    remapped[remapped == 0] = 1  # building -> non-ground (vegetation is already 1)
    remapped[remapped == 4] = 0  # ground -> 0
    return remapped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert 5-class label masks into 3-class and/or 2-class masks.'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Directory containing single-channel 5-class PNG label masks.',
    )
    parser.add_argument(
        '--output-3class',
        type=str,
        default=None,
        help='Output directory for 3-class PNG masks.',
    )
    parser.add_argument(
        '--output-2class',
        type=str,
        default=None,
        help='Output directory for 2-class PNG masks.',
    )
    parser.add_argument(
        '--save-vis',
        action='store_true',
        help='Also save RGB visualizations prefixed with visu_.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.output_3class and not args.output_2class:
        raise ValueError(
            'Specify at least one of --output-3class or --output-2class.'
        )

    png_files = sorted(
        f for f in os.listdir(args.input_dir) if f.lower().endswith('.png')
    )

    if args.output_3class:
        os.makedirs(args.output_3class, exist_ok=True)
        for filename in tqdm(png_files, desc='Remapping 5 -> 3 classes'):
            mask = np.array(Image.open(os.path.join(args.input_dir, filename)))
            remapped = remap_5_to_3(mask)
            Image.fromarray(remapped).save(
                os.path.join(args.output_3class, filename), 'PNG'
            )
            if args.save_vis:
                mask_to_rgb(remapped, 3).save(
                    os.path.join(args.output_3class, f'visu_{filename}'), 'PNG'
                )

    if args.output_2class:
        os.makedirs(args.output_2class, exist_ok=True)
        for filename in tqdm(png_files, desc='Remapping 5 -> 2 classes'):
            mask = np.array(Image.open(os.path.join(args.input_dir, filename)))
            remapped = remap_5_to_2(mask)
            Image.fromarray(remapped).save(
                os.path.join(args.output_2class, filename), 'PNG'
            )
            if args.save_vis:
                mask_to_rgb(remapped, 2).save(
                    os.path.join(args.output_2class, f'visu_{filename}'), 'PNG'
                )


if __name__ == '__main__':
    main()
