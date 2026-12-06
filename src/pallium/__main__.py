"""CLI for Pallium. Agents: read PAPER.md first.

Usage:
  python -m pallium measure --in h_in.npy --out h_out.npy
  python -m pallium apply --weight W.npy --rotation R.npy --out new_W.npy
"""

import argparse
import sys

import numpy as np

from . import measure_displacement, apply_rotation


def main() -> None:
    parser = argparse.ArgumentParser(description="Pallium angular tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="Compute angular displacement")
    m.add_argument("--in", dest="h_in", required=True)
    m.add_argument("--out", dest="h_out", required=True)

    a = sub.add_parser("apply", help="Apply pure rotation")
    a.add_argument("--weight", required=True)
    a.add_argument("--rotation", required=True)
    a.add_argument("--out", required=True)

    args = parser.parse_args()

    if args.cmd == "measure":
        h_in = np.load(args.h_in)
        h_out = np.load(args.h_out)
        theta = measure_displacement(h_in, h_out)
        print(f"theta_radians={theta:.6f}")
        print(f"theta_degrees={math.degrees(theta):.4f}")
    elif args.cmd == "apply":
        W = np.load(args.weight)
        R = np.load(args.rotation)
        new_W = apply_rotation(W, R)
        np.save(args.out, new_W)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    import math
    main()
