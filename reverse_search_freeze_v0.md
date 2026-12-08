Original Reverse-Search Freeze v0
Status: Observed (single model, single procedure, single prompt set)
Do not reinterpret, extend, or re-run. This is the freeze for replication.

```
  "model": "Qwen4-35B-A3B-Q4_K_M",
  "layers": 40,
```

```
  "reverse_ranking": [
    9,
    19,
    10,
    3,
    4,
    11,
    5,
    12
  ],
```

For zero-based block i, `python -m pallium measure` compared `l_out-(i-1)` with `l_out-i`. Block 0 has no preceding layer output.

After synchronization, `ggml_backend_tensor_get` copies the final prompt position to host memory. Each `<prompt_id>/l_out-<i>.npy` contains all four streams of 2,048 float32 elements in native order, flattened to 8,192 values without pooling or channel selection. The previous block’s output is the next block’s incoming residual, before any block-specific computation. The last block is captured before the final head mixer.

Under the [frozen protocol](docs/REVERSE_PROTOCOL.md), each search targeted the recorded angle in radians and the measured norm of the residual update. The context ended at the measured layer output and included up to eight preceding outputs from the same prompt. The package uses the last vector as its anchor. Each call tested that vector and 32 noise candidates with seed 42. Acceptance required an angle error ≤ 0.05 rad and a relative magnitude error ≤ 0.10.

```python
def measure_displacement(h_in: np.ndarray, h_out: np.ndarray) -> float:
    """Angular displacement (radians) between pre- and post-layer residual activations.

    theta = arccos( <h_in, h_out> / (||h_in|| * ||h_out||) )
    """
    if h_in.shape != h_out.shape:
        raise ValueError("activation shapes must match")
    norm_in = np.linalg.norm(h_in)
    norm_out = np.linalg.norm(h_out)
    if norm_in == 0 or norm_out == 0:
        return 0.0
    cos = np.dot(h_in.flatten(), h_out.flatten()) / (norm_in * norm_out)
    cos = float(np.clip(cos, -1.0, 1.0))
    return float(math.acos(cos))


def residual_magnitude(h_in: np.ndarray, h_out: np.ndarray) -> float:
    return float(np.linalg.norm(h_out - h_in))
```

[prompts.json](https://github.com/jacksonjp0311-gif/pallium/blob/63459365882e4b8ab6843899caba72030f55bf7e/prompts.json)

```
    "prompts.json": "4983da5d79580aa19035f2fbd84c001bd627b557961b9d567d4c1ffa45d602e3",
```

[src/pallium/__init__.py](https://github.com/jacksonjp0311-gif/pallium/blob/63459365882e4b8ab6843899caba72030f55bf7e/src/pallium/__init__.py) · [docs/REVERSE_PROTOCOL.md](https://github.com/jacksonjp0311-gif/pallium/blob/63459365882e4b8ab6843899caba72030f55bf7e/docs/REVERSE_PROTOCOL.md)

```powershell
& $py -B ../reverse_rank.py ../capture ../reverse-forward-check
```

```python
for row in rows:
    pid, i = row['prompt_id'], row['layer']
    residuals = vectors[pid]
    x,y = residuals[i-1:i+1]
    s = pa.angle_sensitivity(x,y,eps=1e-4)
    mag = pa.residual_magnitude(x,y)
    start = max(0,i-8)
    context = residuals[start:i+1]
    assert context[-1] is y and len(context) <= 9
    accepted = pa.constrained_backward_search(
        target_angle=row['theta_radians'],target_magnitude=mag,context_residuals=context,
        tolerance_rad=0.05,mag_tol=0.10,n_candidates=32,seed=42)
```

```python
def constrained_backward_search(
    target_angle: float,
    target_magnitude: float,
    context_residuals: List[np.ndarray],
    tolerance_rad: float = 0.05,
    mag_tol: float = 0.10,
    n_candidates: int = 32,
    seed: int = 42,
) -> List[Tuple[float, float]]:
    """
    Bounded search for input directions that reproduce the measured forward angle
    and magnitude. Returns list of (match_confidence, reconstructed_angle).
    """
    accepted = []
    if not context_residuals:
        return accepted
    base = context_residuals[-1]
    candidates = [base]
    rng = np.random.default_rng(seed=seed)
    for _ in range(n_candidates):
        noise = rng.normal(0, 0.02, size=base.shape)
        candidates.append(base + noise)
    for cand in candidates:
        recon_angle = measure_displacement(cand, context_residuals[-1])
        recon_mag = residual_magnitude(cand, context_residuals[-1])
        angle_ok = abs(recon_angle - target_angle) <= tolerance_rad
        mag_ok = abs(recon_mag - target_magnitude) / max(target_magnitude, 1e-8) <= mag_tol
        if angle_ok and mag_ok:
            conf = 1.0 - (abs(recon_angle - target_angle) / tolerance_rad)
            accepted.append((conf, recon_angle))
    return accepted
```

[rankings.json](https://github.com/jacksonjp0311-gif/pallium/blob/63459365882e4b8ab6843899caba72030f55bf7e/rankings.json)

```
  "reverse_totals": {
    "searches": 780,
    "candidates_tested": 25740,
    "accepted_candidates": 969,
    "matched_pairs": 32,
    "matched_layers": 8
  },
```

### Reverse matches by confidence

| Rank | Layer | Mean best confidence | Matched prompts out of 20 | Accepted candidates |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 0.935572 | 3 | 95 |
| 2 | 19 | 0.839042 | 1 | 32 |
| 3 | 10 | 0.829366 | 7 | 224 |
| 4 | 3 | 0.826289 | 2 | 35 |
| 5 | 4 | 0.796539 | 2 | 64 |
| 6 | 11 | 0.752089 | 9 | 272 |
| 7 | 5 | 0.558220 | 6 | 183 |
| 8 | 12 | 0.491229 | 2 | 64 |

[Raw rankings and per-pair matches](rankings.json) include all 39 layers. The remaining 31 layers had zero accepted candidates.
