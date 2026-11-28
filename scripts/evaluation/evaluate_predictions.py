#!/usr/bin/env python3
"""Evaluate semantic segmentation predictions against ground-truth label masks.

Computes class-wise Precision, Recall, F1-score, IoU, macro averages, Overall
Accuracy (OA), raw and row-normalized confusion matrices, RGB colorized
predictions, and pixel-level error maps (green=correct, red=misclassified,
black=ignore).
"""

import argparse
import csv
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)

COLOR_LABELS: Dict[int, List[Tuple[str, int, Tuple[int, int, int]]]] = {
    2: [
        ('background', 255, (0, 0, 0)),
        ('ground', 0, (0, 255, 128)),
        ('non-ground', 1, (255, 128, 0)),
    ],
    3: [
        ('background', 255, (0, 0, 0)),
        ('ground', 0, (0, 255, 128)),
        ('vegetation', 1, (0, 128, 0)),
        ('building', 2, (255, 0, 0)),
    ],
    5: [
        ('background', 255, (0, 0, 0)),
        ('building', 0, (255, 0, 0)),
        ('vegetation', 1, (0, 128, 0)),
        ('farmland', 2, (255, 128, 0)),
        ('road', 3, (0, 0, 128)),
        ('ground', 4, (0, 255, 128)),
    ],
}

DIFF_PALETTE: List[Tuple[str, int, Tuple[int, int, int]]] = [
    ('ignore', 0, (0, 0, 0)),
    ('correct', 1, (0, 255, 0)),
    ('misclassified', 2, (255, 0, 0)),
]


def apply_color_map(
    mask: np.ndarray,
    palette: List[Tuple[str, int, Tuple[int, int, int]]],
    gt_mask: np.ndarray = None,
    ignore_index: int = 255,
) -> Image.Image:
    """Map single-channel class IDs to an RGB image."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for _, tag, rgb in palette:
        if tag == ignore_index:
            continue
        sel = mask == tag
        if gt_mask is not None:
            sel = np.logical_and(sel, gt_mask != ignore_index)
        color_mask[sel] = rgb
    return Image.fromarray(color_mask)


def create_diff_map(
    pred: np.ndarray, gt: np.ndarray, ignore_index: int = 255
) -> np.ndarray:
    """Create pixel-wise error mask: 0=ignore, 1=correct, 2=misclassified."""
    diff = np.zeros_like(pred, dtype=np.uint8)
    diff[pred == gt] = 1
    diff[pred != gt] = 2
    diff[gt == ignore_index] = 0
    return diff


def calculate_metrics(
    preds: np.ndarray, gts: np.ndarray, num_classes: int, ignore_index: int = 255
):
    """Calculate per-class Precision, Recall, F1, IoU, OA, and confusion matrix."""
    valid = gts != ignore_index
    preds_valid = preds[valid]
    gts_valid = gts[valid]
    labels = list(range(num_classes))

    precision = precision_score(
        gts_valid, preds_valid, average=None, labels=labels, zero_division=0
    )
    recall = recall_score(
        gts_valid, preds_valid, average=None, labels=labels, zero_division=0
    )
    f1 = f1_score(
        gts_valid, preds_valid, average=None, labels=labels, zero_division=0
    )
    iou = jaccard_score(
        gts_valid, preds_valid, average=None, labels=labels, zero_division=0
    )
    oa = accuracy_score(gts_valid, preds_valid)
    cm = confusion_matrix(gts_valid, preds_valid, labels=labels)
    return precision, recall, f1, iou, oa, cm


def save_confusion_matrix(
    cm: np.ndarray, class_names: List[str], save_path: str, normalize: bool = True
) -> None:
    """Plot and save a confusion matrix (row-normalized percentages or counts)."""
    plt.figure(figsize=(8, 6))
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(
            cm.astype(np.float64) * 100.0,
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums != 0,
        )
        fmt = '.2f'
        cbar_label = 'Percentage (%)'
    else:
        cm_plot = cm
        fmt = 'd'
        cbar_label = 'Pixel Count'

    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': cbar_label},
    )
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def save_metrics_csv(
    precision: np.ndarray,
    recall: np.ndarray,
    f1: np.ndarray,
    iou: np.ndarray,
    oa: float,
    cm: np.ndarray,
    class_names: List[str],
    output_dir: str,
) -> None:
    """Save class-wise metrics and confusion matrix to CSV files."""
    metrics_path = os.path.join(output_dir, 'metrics.csv')
    with open(metrics_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['class', 'precision', 'recall', 'f1_score', 'iou'])
        for i, name in enumerate(class_names):
            writer.writerow(
                [
                    name,
                    f'{precision[i]:.4f}',
                    f'{recall[i]:.4f}',
                    f'{f1[i]:.4f}',
                    f'{iou[i]:.4f}',
                ]
            )
        writer.writerow(
            [
                'Mean',
                f'{np.mean(precision):.4f}',
                f'{np.mean(recall):.4f}',
                f'{np.mean(f1):.4f}',
                f'{np.mean(iou):.4f}',
            ]
        )
        writer.writerow(['Overall Accuracy', '', '', '', f'{oa:.4f}'])

    cm_path = os.path.join(output_dir, 'confusion_matrix.csv')
    with open(cm_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['true\\pred'] + class_names)
        for i, row in enumerate(cm):
            writer.writerow([class_names[i]] + [int(v) for v in row])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate segmentation masks and generate visualizations.'
    )
    parser.add_argument(
        '--pred-dir',
        type=str,
        required=True,
        help='Directory containing single-channel predicted PNG masks.',
    )
    parser.add_argument(
        '--gt-dir',
        type=str,
        required=True,
        help='Directory containing matching ground-truth PNG masks.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Directory to write metrics, confusion matrices, and visual maps.',
    )
    parser.add_argument(
        '--num-classes',
        type=int,
        choices=[2, 3, 5],
        required=True,
        help='Class granularity level (2, 3, or 5).',
    )
    parser.add_argument(
        '--ignore-index',
        type=int,
        default=255,
        help='Label value excluded from evaluation (default: 255).',
    )
    parser.add_argument(
        '--skip-visuals',
        action='store_true',
        help='Compute metrics and confusion matrix only without saving per-tile visuals.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    palette = COLOR_LABELS[args.num_classes]
    class_names = [name for name, tag, _ in palette if tag != args.ignore_index]

    if not args.skip_visuals:
        pred_vis_dir = os.path.join(args.output_dir, 'colored_predictions')
        diff_vis_dir = os.path.join(args.output_dir, 'diff_maps')
        os.makedirs(pred_vis_dir, exist_ok=True)
        os.makedirs(diff_vis_dir, exist_ok=True)

    pred_files = sorted(
        f for f in os.listdir(args.pred_dir) if f.lower().endswith('.png')
    )
    if not pred_files:
        raise FileNotFoundError(f'No PNG masks found in {args.pred_dir}')

    all_preds = []
    all_gts = []

    for filename in pred_files:
        pred_path = os.path.join(args.pred_dir, filename)
        gt_path = os.path.join(args.gt_dir, filename)
        if not os.path.exists(gt_path):
            print(f'Ground truth not found for {filename}, skipping.')
            continue

        pred = np.array(Image.open(pred_path))
        gt = np.array(Image.open(gt_path))
        all_preds.append(pred.ravel())
        all_gts.append(gt.ravel())

        if not args.skip_visuals:
            apply_color_map(pred, palette, gt, args.ignore_index).save(
                os.path.join(pred_vis_dir, filename)
            )
            diff = create_diff_map(pred, gt, args.ignore_index)
            apply_color_map(diff, DIFF_PALETTE, ignore_index=-1).save(
                os.path.join(diff_vis_dir, filename)
            )

    precision, recall, f1, iou, oa, cm = calculate_metrics(
        np.concatenate(all_preds),
        np.concatenate(all_gts),
        args.num_classes,
        args.ignore_index,
    )

    print('=== Evaluation Summary ===')
    for i, name in enumerate(class_names):
        print(
            f'{name:12s} | P: {precision[i]:.4f} | R: {recall[i]:.4f} | '
            f'F1: {f1[i]:.4f} | IoU: {iou[i]:.4f}'
        )
    print(
        f'Mean         | P: {np.mean(precision):.4f} | R: {np.mean(recall):.4f} | '
        f'F1: {np.mean(f1):.4f} | IoU: {np.mean(iou):.4f}'
    )
    print(f'Overall Acc  | {oa:.4f}')

    save_metrics_csv(
        precision, recall, f1, iou, oa, cm, class_names, args.output_dir
    )
    save_confusion_matrix(
        cm,
        class_names,
        os.path.join(args.output_dir, 'confusion_matrix_normalized.png'),
        normalize=True,
    )
    save_confusion_matrix(
        cm,
        class_names,
        os.path.join(args.output_dir, 'confusion_matrix_counts.png'),
        normalize=False,
    )
    print(f'Results written to {args.output_dir}')


if __name__ == '__main__':
    main()
