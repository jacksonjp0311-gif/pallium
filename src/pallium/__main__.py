"""CLI for Pallium. Agents: read PAPER.md first.

Usage:
  python -m pallium measure --in h_in.npy --out h_out.npy
  python -m pallium apply --weight W.npy --rotation R.npy --out new_W.npy
  python -m pallium sensitivity --in h_in.npy --out h_out.npy
  python -m pallium reverse --target-angle A --target-mag M --context dir/ --out report.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import (
    measure_displacement,
    residual_magnitude,
    angle_sensitivity,
    constrained_backward_search,
    apply_rotation,
)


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

    s = sub.add_parser("sensitivity", help="Compute angle sensitivity")
    s.add_argument("--in", dest="h_in", required=True)
    s.add_argument("--out", dest="h_out", required=True)

    r = sub.add_parser("reverse", help="Constrained backward search")
    r.add_argument("--target-angle", type=float, required=True)
    r.add_argument("--target-mag", type=float, required=True)
    r.add_argument("--context", required=True, help="Directory of residual .npy files")
    r.add_argument("--out", required=True)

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
    elif args.cmd == "sensitivity":
        h_in = np.load(args.h_in)
        h_out = np.load(args.h_out)
        sens = angle_sensitivity(h_in, h_out)
        print(f"sensitivity={sens:.6f}")
    elif args.cmd == "reverse":
        ctx_dir = Path(args.context)
        residuals = [np.load(p) for p in sorted(ctx_dir.glob("*.npy"))]
        accepted = constrained_backward_search(args.target_angle, args.target_mag, residuals)
        report = {
            "target_angle": args.target_angle,
            "target_magnitude": args.target_mag,
            "accepted": [{"confidence": c, "angle": a} for c, a in accepted],
            "count": len(accepted),
        }
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out} ({len(accepted)} accepted)")


if __name__ == "__main__":
    main()
