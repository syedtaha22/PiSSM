"""
Write a randomly initialized checkpoint of a real model's shape.

Usage:
    python scripts/make_synthetic_checkpoint.py mamba-130m checkpoints/synth-mamba-130m
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.synthetic import PRESETS, write_checkpoint


def main() -> None:
    """
    Parse arguments and write the checkpoint.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("preset", choices=sorted(PRESETS))
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    write_checkpoint(args.preset, args.out_dir, args.seed)
    print(f"wrote {args.preset} to {args.out_dir}")


if __name__ == "__main__":
    main()
