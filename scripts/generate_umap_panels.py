"""Render the fifteen 600-ppi Figure 4 UMAP PNG panels into an external directory."""
from pathlib import Path
import argparse


def main():
    from biodkm.cli import main as cli
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    return cli(['--root', str(args.root), 'umap-figures', '--output-dir', args.output_dir])


if __name__ == '__main__':
    raise SystemExit(main())
