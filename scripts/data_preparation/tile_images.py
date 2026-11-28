#!/usr/bin/env python3
"""Pad and tile large historical aerial images or label masks into fixed-size PNG patches.

Images are padded on the bottom and right edges before slicing into regular tiles
(default 256x256 pixels, zero overlap). Use --mode mask with --pad-val 255 when
tiling single-channel class-index label masks so padded regions are ignored during
training and evaluation.
"""

import argparse
import os

import numpy as np
from PIL import Image
from tqdm import tqdm


def tile_single_image(
    image_path: str,
    output_dir: str,
    tile_size: int = 256,
    overlap: int = 0,
    mode: str = 'rgb',
    pad_val: int = 0,
) -> int:
    """Slice one image or label mask into padded tiles and save as PNG."""
    img = Image.open(image_path)
    if mode == 'rgb':
        img_array = np.array(img.convert('RGB'))
        padded = np.pad(
            img_array,
            ((0, tile_size), (0, tile_size), (0, 0)),
            mode='constant',
            constant_values=pad_val,
        )
    elif mode in ('gray', 'mask'):
        img_array = np.array(img.convert('L'))
        padded = np.pad(
            img_array,
            ((0, tile_size), (0, tile_size)),
            mode='constant',
            constant_values=pad_val,
        )
    else:
        raise ValueError(f'Unsupported mode: {mode}')

    new_h, new_w = padded.shape[:2]
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError('tile_size must be strictly greater than overlap.')

    x_steps = (new_w - tile_size) // stride + 1
    y_steps = (new_h - tile_size) // stride + 1

    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    pil_mode = 'RGB' if mode == 'rgb' else 'L'

    count = 0
    for i in range(y_steps):
        for j in range(x_steps):
            y_start = i * stride
            x_start = j * stride
            tile = padded[
                y_start : y_start + tile_size, x_start : x_start + tile_size
            ]
            out_path = os.path.join(output_dir, f'{stem}_{i}_{j}.png')
            Image.fromarray(tile.astype(np.uint8), mode=pil_mode).save(out_path)
            count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Pad and tile aerial images or single-channel label masks.'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Directory containing input PNG/TIF images or label masks.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Directory where tiled PNG files will be saved.',
    )
    parser.add_argument(
        '--tile-size',
        type=int,
        default=256,
        help='Square tile dimension in pixels (default: 256).',
    )
    parser.add_argument(
        '--overlap',
        type=int,
        default=0,
        help='Overlap between adjacent tiles in pixels (default: 0).',
    )
    parser.add_argument(
        '--mode',
        choices=['rgb', 'gray', 'mask'],
        default='rgb',
        help='rgb: 3-channel PNG (for images); gray/mask: 1-channel PNG (for labels).',
    )
    parser.add_argument(
        '--pad-val',
        type=int,
        default=None,
        help='Constant padding value (defaults to 255 for mask mode, 0 otherwise).',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pad_val = args.pad_val
    if pad_val is None:
        pad_val = 255 if args.mode == 'mask' else 0

    valid_exts = ('.png', '.tif', '.tiff', '.jpg', '.jpeg')
    files = sorted(
        f for f in os.listdir(args.input_dir) if f.lower().endswith(valid_exts)
    )

    total_tiles = 0
    for filename in tqdm(files, desc=f'Tiling ({args.mode})'):
        total_tiles += tile_single_image(
            image_path=os.path.join(args.input_dir, filename),
            output_dir=args.output_dir,
            tile_size=args.tile_size,
            overlap=args.overlap,
            mode=args.mode,
            pad_val=pad_val,
        )
    print(f'Saved {total_tiles} tiles to {args.output_dir}')


if __name__ == '__main__':
    main()
