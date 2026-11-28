#!/usr/bin/env python3
"""Plot training loss and pixel accuracy curves from an MMEngine JSON log file."""

import argparse
import json
import os

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Plot training loss and segmentation accuracy from MMEngine JSON logs.'
    )
    parser.add_argument(
        '--log-file',
        type=str,
        required=True,
        help='Path to the MMEngine JSON log file (e.g., work_dirs/<exp>/<ts>/vis_data/<ts>.json).',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Directory to save the generated plot PNG.',
    )
    parser.add_argument(
        '--name',
        type=str,
        required=True,
        help='Experiment label used in the plot title and output filename.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    loss_iters, decode_losses = [], []
    acc_iters, decode_accs = [], []

    with open(args.log_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            step = record.get('iter') or record.get('step')
            if step is None:
                continue
            if 'decode.loss_ce' in record:
                loss_iters.append(step)
                decode_losses.append(record['decode.loss_ce'])
            if 'decode.acc_seg' in record:
                acc_iters.append(step)
                decode_accs.append(record['decode.acc_seg'])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(loss_iters, decode_losses, label='Decode CE Loss', color='tab:blue')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.set_title(f'{args.name} - Training Loss Curve')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()

    ax2.plot(acc_iters, decode_accs, label='Decode Pixel Accuracy', color='tab:green')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title(f'{args.name} - Training Accuracy Curve')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    out_path = os.path.join(args.output_dir, f'{args.name}_loss_acc_plot.png')
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f'Saved training curve plot to {out_path}')


if __name__ == '__main__':
    main()
