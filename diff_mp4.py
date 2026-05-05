#!/usr/bin/env python3
"""Compare the first frame of two mp4 files and write a diff image."""

import argparse
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", help="first mp4")
    p.add_argument("b", help="second mp4")
    p.add_argument("-o", "--output", default="diff.png", help="output image (default: diff.png)")
    args = p.parse_args()

    a = iio.imread(args.a, index=0)
    b = iio.imread(args.b, index=0)

    if a.shape != b.shape:
        print(f"shape mismatch: {a.shape} vs {b.shape}", file=sys.stderr)
        return 1

    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)
    iio.imwrite(args.output, diff)
    print(
        f"max={diff.max()} mean={diff.mean():.3f} "
        f"-> {Path(args.output)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
