#!/usr/bin/env python3
"""Run non-parametric statistical significance tests across segmentation models.

Computes per-image macro IoU across test tiles for each evaluated architecture,
runs the omnibus Friedman test, and performs post-hoc pairwise Wilcoxon
signed-rank tests (alpha = 0.05). Outputs CSV summaries and a p-value heatmap.

Example:
    python scripts/evaluation/statistical_tests.py \\
        --gt-dir data/historic/256x256_5class/test_label \\
        --num-classes 5 \\
        --output-dir outputs/stats_5class \\
        --model PSPNet=work_dirs/pspnet_5class/masks \\
        --model DeepLabv3+=work_dirs/deeplabv3plus_5class/masks \\
        --model HRNet=work_dirs/hrnet_5class/masks \\
        --model ConvNeXt=work_dirs/convnext_5class/masks \\
        --model ViT=work_dirs/vit_5class/masks \\
        --model SwinT=work_dirs/swin_5class/masks \\
        --model BEiT=work_dirs/beit_5class/masks
"""

import argparse
import os
from itertools import combinations
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from scipy import stats
from sklearn.metrics import jaccard_score


def calculate_iou_per_image(
    pred: np.ndarray,
    gt: np.ndarray,
    labels: List[int],
    ignore_index: int = 255,
) -> float:
    """Compute macro-averaged IoU for a single test tile."""
    pred_flat = pred.ravel()
    gt_flat = gt.ravel()
    valid = gt_flat != ignore_index
    if not np.any(valid):
        return float('nan')
    return float(
        jaccard_score(
            gt_flat[valid],
            pred_flat[valid],
            average='macro',
            labels=labels,
            zero_division=0,
        )
    )


def parse_model_specs(specs: List[str]) -> Dict[str, str]:
    models: Dict[str, str] = {}
    for item in specs:
        if '=' not in item:
            raise ValueError(
                f'Invalid --model format "{item}". Expected NAME=DIRECTORY.'
            )
        name, path = item.split('=', 1)
        models[name.strip()] = path.strip()
    if len(models) < 3:
        raise ValueError('Provide at least three --model NAME=DIR entries.')
    return models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Friedman and post-hoc Wilcoxon signed-rank tests on per-image mIoU.'
    )
    parser.add_argument(
        '--gt-dir',
        type=str,
        required=True,
        help='Directory containing ground-truth PNG label masks.',
    )
    parser.add_argument(
        '--model',
        action='append',
        required=True,
        help='Model prediction directory as NAME=DIR (specify at least 3 times).',
    )
    parser.add_argument(
        '--num-classes',
        type=int,
        choices=[2, 3, 5],
        required=True,
        help='Number of semantic classes (2, 3, or 5).',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Directory where CSV tables and p-value heatmap will be saved.',
    )
    parser.add_argument(
        '--ignore-index',
        type=int,
        default=255,
        help='Label ID ignored during IoU calculation (default: 255).',
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.05,
        help='Significance threshold (default: 0.05).',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dirs = parse_model_specs(args.model)
    model_names = list(model_dirs.keys())
    labels = list(range(args.num_classes))
    os.makedirs(args.output_dir, exist_ok=True)

    image_files = sorted(
        f for f in os.listdir(args.gt_dir) if f.lower().endswith('.png')
    )
    scores: Dict[str, List[float]] = {m: [] for m in model_names}
    valid_names: List[str] = []

    for filename in image_files:
        gt = np.array(Image.open(os.path.join(args.gt_dir, filename)))
        row = {}
        missing = False
        for m_name, m_dir in model_dirs.items():
            pred_path = os.path.join(m_dir, filename)
            if not os.path.exists(pred_path):
                missing = True
                break
            pred = np.array(Image.open(pred_path))
            row[m_name] = calculate_iou_per_image(
                pred, gt, labels, args.ignore_index
            )
        if not missing:
            valid_names.append(filename)
            for m_name in model_names:
                scores[m_name].append(row[m_name])

    df_scores = pd.DataFrame(scores, index=valid_names).dropna()
    if len(df_scores) < 5:
        raise RuntimeError(
            f'Insufficient common test images ({len(df_scores)}); at least 5 required.'
        )

    df_scores.to_csv(os.path.join(args.output_dir, 'per_image_miou.csv'))

    # Omnibus Friedman test
    friedman_stat, friedman_p = stats.friedmanchisquare(
        *[df_scores[m] for m in model_names]
    )
    print(
        f'Friedman test ({len(df_scores)} images): '
        f'chi2={friedman_stat:.4f}, p={friedman_p:.6e}'
    )

    pd.DataFrame(
        [
            {
                'num_images': len(df_scores),
                'friedman_statistic': friedman_stat,
                'p_value': friedman_p,
                'significant': friedman_p < args.alpha,
            }
        ]
    ).to_csv(os.path.join(args.output_dir, 'friedman_test.csv'), index=False)

    # Post-hoc pairwise Wilcoxon signed-rank tests
    p_matrix = pd.DataFrame(
        np.ones((len(model_names), len(model_names))),
        index=model_names,
        columns=model_names,
    )
    pairwise_rows = []
    for m1, m2 in combinations(model_names, 2):
        try:
            w_stat, p_val = stats.wilcoxon(
                df_scores[m1], df_scores[m2], zero_method='wilcox'
            )
        except ValueError:
            w_stat, p_val = 0.0, 1.0

        p_matrix.loc[m1, m2] = p_val
        p_matrix.loc[m2, m1] = p_val
        pairwise_rows.append(
            {
                'model_1': m1,
                'model_2': m2,
                'wilcoxon_statistic': float(w_stat),
                'p_value': float(p_val),
                'significant': bool(p_val < args.alpha),
            }
        )

    df_wilcoxon = pd.DataFrame(pairwise_rows)
    df_wilcoxon.to_csv(
        os.path.join(args.output_dir, 'wilcoxon_pairwise.csv'), index=False
    )

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        p_matrix,
        annot=True,
        fmt='.4f',
        cmap='coolwarm_r',
        vmin=0.0,
        vmax=0.1,
        cbar_kws={'label': 'p-value (Wilcoxon Signed-Rank)'},
    )
    plt.title(f'Pairwise Wilcoxon Signed-Rank p-values ({args.num_classes}-Class)')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'wilcoxon_heatmap.png'), dpi=300)
    plt.close()
    print(f'Statistical test outputs saved to {args.output_dir}')


if __name__ == '__main__':
    main()
