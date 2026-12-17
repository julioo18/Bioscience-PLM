"""Run pinned model sizes sequentially, each in an isolated process."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .data import WINDOW_POLICIES
from .studies import DEFAULT_STUDY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/esm2-scale.json'))
    parser.add_argument('--sizes', nargs='+', default=['35m', '150m', '650m'])
    parser.add_argument('--output', type=Path, default=DEFAULT_STUDY.zero_shot / 'new_run')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_STUDY.raw_dir)
    parser.add_argument('--assay-id')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--limit-positions', type=int)
    parser.add_argument('--window-policy', choices=WINDOW_POLICIES, default='forbid')
    args = parser.parse_args()
    presets = {p['name']: p for p in json.loads(args.config.read_text())}
    if len(set(args.sizes)) != len(args.sizes) or set(args.sizes) - presets.keys():
        parser.error('Sizes must be unique names in the configuration')
    for size in args.sizes:
        destination = args.output / size
        if destination.exists() and any(destination.iterdir()):
            parser.error(f'Output is not empty: {destination}; choose a fresh output root')
    for size in args.sizes:
        p = presets[size]
        command = [sys.executable, '-m', 'bioscience_plm', 'run', '--model', p['model'],
                   '--revision', p['revision'], '--batch-size', str(p['batch_size']),
                   '--device', args.device, '--data-dir', str(args.data_dir),
                   '--output', str(args.output / size)]
        if args.assay_id is not None:
            command += ['--assay-id', args.assay_id]
        if args.limit_positions is not None:
            command += ['--limit-positions', str(args.limit_positions)]
        if args.window_policy != 'forbid':
            command += ['--window-policy', args.window_policy]
        print(f'Running {size}', flush=True)
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
