#!/usr/bin/env python3
"""Split paired image and label tiles into train, validation, and test folders.

Follows the 70% / 15% / 15% random split (seed=42) used in the study, producing
the directory layout expected by MMSegmentation's BaseSegDataset configs:
    <output-dir>/
        train/        train_label/
        val/          val_label/
        test/         test_label/
"""

import argparse
import os
import random
import shutil
from typing import List

from tqdm import tqdm


def copy_pairs(
    filenames: List[str],
    src_img_dir: str,
    src_label_dir: str,
    dst_img_dir: str,
    dst_label_dir: str,
) -> None:
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_label_dir, exist_ok=True)
    for name in tqdm(filenames, desc=f'Copying -> {os.path.basename(dst_img_dir)}'):
        src_img = os.path.join(src_img_dir, name)
        src_lbl = os.path.join(src_label_dir, name)
        if not os.path.exists(src_lbl):
            raise FileNotFoundError(f'Missing matching label for {name}: {src_lbl}')
        shutil.copy2(src_img, os.path.join(dst_img_dir, name))
        shutil.copy2(src_lbl, os.path.join(dst_label_dir, name))


def split_dataset(
    img_dir: str,
    label_dir: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError('train_ratio + val_ratio + test_ratio must equal 1.0.')

    random.seed(seed)
    img_files = sorted(
        f for f in os.listdir(img_dir) if os.path.isfile(os.path.join(img_dir, f))
    )
    random.shuffle(img_files)

    total = len(img_files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_files = img_files[:train_end]
    val_files = img_files[train_end:val_end]
    test_files = img_files[val_end:]

    copy_pairs(
        train_files,
        img_dir,
        label_dir,
        os.path.join(output_dir, 'train'),
        os.path.join(output_dir, 'train_label'),
    )
    copy_pairs(
        val_files,
        img_dir,
        label_dir,
        os.path.join(output_dir, 'val'),
        os.path.join(output_dir, 'val_label'),
    )
    copy_pairs(
        test_files,
        img_dir,
        label_dir,
        os.path.join(output_dir, 'test'),
        os.path.join(output_dir, 'test_label'),
    )

    print(
        f'Split {total} tiles (seed={seed}): '
        f'train={len(train_files)}, val={len(val_files)}, test={len(test_files)}'
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Split paired image and label tiles into train/val/test folders.'
    )
    parser.add_argument(
        '--img-dir',
        type=str,
        required=True,
        help='Directory containing tiled input images.',
    )
    parser.add_argument(
        '--label-dir',
        type=str,
        required=True,
        help='Directory containing matching tiled label masks.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Destination root directory (e.g., data/historic/256x256_5class).',
    )
    parser.add_argument('--train-ratio', type=float, default=0.70)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--test-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_dataset(
        img_dir=args.img_dir,
        label_dir=args.label_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
