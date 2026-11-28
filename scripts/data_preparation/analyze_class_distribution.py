#!/usr/bin/env python3
"""Analyze and plot pixel-level class distributions across dataset splits."""

import argparse
import csv
import os
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

CLASS_SCHEMES: Dict[int, List[Tuple[str, int, Tuple[int, int, int]]]] = {
    2: [
        ('ground', 0, (0, 255, 128)),
        ('non-ground', 1, (255, 0, 0)),
    ],
    3: [
        ('ground', 0, (0, 255, 128)),
        ('vegetation', 1, (0, 128, 0)),
        ('building', 2, (255, 0, 0)),
    ],
    5: [
        ('building', 0, (255, 0, 0)),
        ('vegetation', 1, (0, 128, 0)),
        ('farmland', 2, (255, 128, 0)),
        ('road', 3, (0, 0, 128)),
        ('ground', 4, (0, 255, 128)),
    ],
}


def count_class_pixels(
    label_dir: str, scheme: List[Tuple[str, int, Tuple[int, int, int]]]
) -> Dict[str, int]:
    """Count labeled pixels per class (excluding ignore index 255)."""
    counts = {name: 0 for name, _, _ in scheme}
    for root, _, files in os.walk(label_dir):
        for filename in files:
            if not filename.lower().endswith('.png'):
                continue
            label_img = cv2.imread(
                os.path.join(root, filename), cv2.IMREAD_GRAYSCALE
            )
            if label_img is None:
                continue
            for name, tag, _ in scheme:
                counts[name] += int(np.sum(label_img == tag))
    return counts


def plot_distribution(
    counts: Dict[str, int],
    scheme: List[Tuple[str, int, Tuple[int, int, int]]],
    title: str,
    output_path: str,
) -> None:
    """Save a pie chart of pixel class proportions."""
    labels = [name for name, _, _ in scheme]
    values = [counts[name] for name in labels]
    colors = [np.array(rgb) / 255.0 for _, _, rgb in scheme]
    explode = [0.05] * len(labels)

    plt.figure(figsize=(8, 8))
    wedges, texts, autotexts = plt.pie(
        values,
        labels=labels,
        colors=colors,
        explode=explode,
        autopct='%1.1f%%',
        startangle=140,
        wedgeprops=dict(edgecolor='white', linewidth=1.5),
    )
    for text in texts:
        text.set_fontsize(16)
    for autotext in autotexts:
        autotext.set_fontsize(14)
        autotext.set_color('white')

    plt.title(title, fontsize=18)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compute and visualize pixel class distributions for train/val/test splits.'
    )
    parser.add_argument(
        '--dataset-dir',
        type=str,
        required=True,
        help='Dataset directory containing train_label, val_label, and test_label.',
    )
    parser.add_argument(
        '--num-classes',
        type=int,
        choices=[2, 3, 5],
        required=True,
        help='Class granularity level (2, 3, or 5).',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Directory to write summary CSV and pie-chart PNGs.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    scheme = CLASS_SCHEMES[args.num_classes]

    summary_rows = []
    for subset in ('train_label', 'val_label', 'test_label'):
        subset_dir = os.path.join(args.dataset_dir, subset)
        if not os.path.isdir(subset_dir):
            continue
        split_name = subset.replace('_label', '')
        counts = count_class_pixels(subset_dir, scheme)
        total = sum(counts.values())
        for name, _, _ in scheme:
            pct = (100.0 * counts[name] / total) if total > 0 else 0.0
            summary_rows.append([split_name, name, counts[name], f'{pct:.2f}'])

        title = f'{args.num_classes}-Class Distribution ({split_name.capitalize()})'
        out_png = os.path.join(
            args.output_dir, f'{args.num_classes}class_{split_name}.png'
        )
        plot_distribution(counts, scheme, title, out_png)

    csv_path = os.path.join(
        args.output_dir, f'{args.num_classes}class_distribution.csv'
    )
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'class', 'pixel_count', 'percentage'])
        writer.writerows(summary_rows)
    print(f'Saved class distribution summary to {csv_path}')


if __name__ == '__main__':
    main()
