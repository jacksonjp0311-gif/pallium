"""Measure adjacent, unmodified residuals from Pallium's frozen Qwen4 run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np


PROMPTS_SHA256 = "4983da5d79580aa19035f2fbd84c001bd627b557961b9d567d4c1ffa45d602e3"
MODEL = "Qwen4-35B-A3B-Q4_K_M"
UNITS = ("theta_radians", "theta_degrees")


def read_vector(path):
    x = np.load(path, allow_pickle=False)
    if x.ndim != 1 or x.dtype != np.float32 or not np.isfinite(x).all() or not x.any():
        raise ValueError(f"Expected a finite, nonzero float32 vector in {path}")
    return x.astype(np.float64)


def measure(job):
    directory, layer = job
    paths = [directory / f"l_out-{i}.npy" for i in (layer - 1, layer)]
    x, y = map(read_vector, paths)
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch for {paths}")
    cmd = [sys.executable, "-B", "-m", "pallium", "measure", "--in", paths[0], "--out", paths[1]]
    output = subprocess.check_output(cmd, text=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    fields = dict(line.split("=", 1) for line in output.splitlines())
    rad, deg = (float(fields[key]) for key in UNITS)
    # Cross-check the CLI at float64 precision. Bound roundoff in cosine
    # space because arccos becomes ill-conditioned near either endpoint.
    cos = np.clip((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1.0, 1.0)
    eps = 8 * np.finfo(np.float32).eps
    low = math.acos(min(1.0, float(cos) + eps))
    high = math.acos(max(-1.0, float(cos) - eps))
    if not (low - 5e-7 <= rad <= high + 5e-7 and abs(math.degrees(rad) - deg) <= 8e-5):
        raise ValueError(f"CLI disagrees with independent angle for {paths}: {output}")
    return dict(prompt_id=directory.name, layer=layer, theta_radians=rad, theta_degrees=deg)


def summarize(rows, layer):
    subset = [row for row in rows if row["layer"] == layer]
    stats = dict(layer=layer, n=len(subset))
    for unit in UNITS:
        values = [row[unit] for row in subset]
        stats[unit] = dict(mean=statistics.mean(values), std=statistics.pstdev(values),
                           min=min(values), max=max(values))
    return stats


def report(summary, rows):
    selected = {summary[0]["layer"], summary[len(summary) // 2]["layer"], summary[-1]["layer"]}
    lines = [
        "# Pallium first measurement — Open",
        "",
        f"**Open.** We measured {MODEL} on 20 frozen plain-text prompts at the final prompt token. "
        "The llama.cpp b12977 capture tool used `cb_eval` and aliased the native Qwen4Exp "
        "post-FFN tensor name `l_last-i` to `l_out-i` with `ggml_format_name`. "
        "It flattened all residual channels without averaging.",
        "",
        "For zero-based block i, `python -m pallium measure` compared `l_out-(i-1)` with "
        "`l_out-i`. Block 0 has no preceding layer output. The table shows degrees for "
        "early, middle and late blocks. SD is the population standard deviation across prompts.",
        "",
        "| Block | Mean (°) | SD (°) | Min (°) | Max (°) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        if row["layer"] in selected:
            d = row["theta_degrees"]
            lines.append(f"| {row['layer']} | {d['mean']:.4f} | {d['std']:.4f} | {d['min']:.4f} | {d['max']:.4f} |")
    by_sd = sorted(summary, key=lambda row: row["theta_degrees"]["std"])
    low, high = by_sd[0], by_sd[-1]
    peak = max((r for r in rows if r["layer"] == high["layer"]), key=lambda r: r["theta_degrees"])
    median_sd = statistics.median(r["theta_degrees"]["std"] for r in summary)
    lines += [
        "",
        f"Across {len(summary)} measured blocks, prompt-to-prompt SD ranged from "
        f"{low['theta_degrees']['std']:.4f}° at block {low['layer']} to "
        f"{high['theta_degrees']['std']:.4f}° at block {high['layer']}. "
        f"The median block SD was {median_sd:.4f}°. At block {high['layer']}, "
        f"prompt `{peak['prompt_id']}` reached {peak['theta_degrees']:.4f}°. "
        "No stability threshold was specified, so this spread is descriptive. "
        "No rotations, weight edits or controls were performed.",
        "",
        "`measurements.json` gives every angle and per-block statistics in radians and degrees "
        "at the CLI’s reported precision. See [capture notes](CAPTURE.md) for details.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--prompts", type=Path, default=Path("prompts.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    data = args.prompts.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != PROMPTS_SHA256:
        parser.error("prompts.json differs from the frozen list")
    ids = [item["prompt_id"] for item in json.loads(data)]
    if len(ids) != 20 or len(set(ids)) != 20:
        parser.error("expected 20 distinct prompt IDs")
    if args.layers != sorted(set(args.layers)) or min(args.layers) < 1:
        parser.error("layers must be increasing, unique and positive")
    jobs = [(args.capture / pid, layer) for pid in ids for layer in args.layers]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(measure, jobs))
    summary = [summarize(rows, layer) for layer in args.layers]
    result = dict(status="Open", model=MODEL, build="b12977", prompts_sha256=PROMPTS_SHA256,
                  position="final prompt token", std_ddof=0, measurements=rows, summary=summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "measurements.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (args.out_dir / "RESULTS.md").write_text(report(summary, rows), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
