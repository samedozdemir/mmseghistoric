#!/usr/bin/env python3
"""Compute per-channel pixel mean and standard deviation across an image directory.

Used to derive dataset-specific normalization constants for MMSegmentation's
SegDataPreProcessor (e.g., mean=[109.24, 109.24, 109.24], std=[40.66, 40.66, 40.66]).
"""

import argparse
import os

import numpy as np
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compute channel-wise mean and standard deviation for a directory of images.'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Directory containing PNG/JPG/TIF images.',
    )
    parser.add_argument(
        '--grayscale',
        action='store_true',
        help='Compute single-channel grayscale statistics instead of 3-channel RGB.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    valid_exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    files = sorted(
        f for f in os.listdir(args.input_dir) if f.lower().endswith(valid_exts)
    )
    if not files:
        raise FileNotFoundError(f'No supported images found in {args.input_dir}')

    means = []
    stds = []

    for filename in tqdm(files, desc='Computing statistics'):
        img_path = os.path.join(args.input_dir, filename)
        img = Image.open(img_path)
        if args.grayscale:
            arr = np.array(img.convert('L'), dtype=np.float32)
            means.append([arr.mean()])
            stds.append([arr.std()])
        else:
            arr = np.array(img.convert('RGB'), dtype=np.float32)
            means.append(arr.mean(axis=(0, 1)))
            stds.append(arr.std(axis=(0, 1)))

    mean_avg = np.mean(means, axis=0)
    std_avg = np.mean(stds, axis=0)

    print(f'Processed {len(files)} images from {args.input_dir}')
    if args.grayscale:
        print(f'Mean (Gray): {mean_avg[0]:.2f}')
        print(f'Std  (Gray): {std_avg[0]:.2f}')
    else:
        print(f'Mean (R, G, B): {[round(float(x), 2) for x in mean_avg]}')
        print(f'Std  (R, G, B): {[round(float(x), 2) for x in std_avg]}')


if __name__ == '__main__':
    main()
