# Pallium first measurement — Open

**Open.** We measured Qwen4-35B-A3B-Q4_K_M on 20 frozen plain-text prompts at the final prompt token. The llama.cpp b12977 capture tool used `cb_eval` and aliased the native Qwen4Exp post-FFN tensor name `l_last-i` to `l_out-i` with `ggml_format_name`. It flattened all residual channels without averaging.

For zero-based block i, `python -m pallium measure` compared `l_out-(i-1)` with `l_out-i`. Block 0 has no preceding layer output. The table shows degrees for early, middle and late blocks. SD is the population standard deviation across prompts.

| Block | Mean (°) | SD (°) | Min (°) | Max (°) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 14.4672 | 1.7426 | 11.5705 | 18.9261 |
| 20 | 14.7425 | 3.5694 | 9.0008 | 22.9483 |
| 39 | 17.1082 | 2.8668 | 12.7150 | 22.9841 |

Across 39 measured blocks, prompt-to-prompt SD ranged from 1.0504° at block 27 to 7.1973° at block 4. The median block SD was 2.3533°. At block 4, prompt `p02` reached 45.4418°. No stability threshold was specified, so this spread is descriptive. No rotations, weight edits or controls were performed.

`measurements.json` gives every angle and per-block statistics in radians and degrees at the CLI’s reported precision. See [capture notes](CAPTURE.md) for details.

## Reverse and Sensitivity — Open

**2026-12-07 · 39 layers · 20 prompts · 780 adjacent residual pairs**

**Agreement set (zero-based layers) — 3, 4, 5, 9, 10.** The reverse search accepted 969 of 25,740 candidates across 32 of 780 prompt-layer pairs. Eight layers had at least one accepted match.

All 800 original capture hashes matched. Replaying the forward measurement reproduced both the original report and `measurements.json` byte for byte. We used the original float32 vectors and computed `angle_sensitivity` independently for each pair with the package default ε = 0.0001.

Under the [frozen protocol](docs/REVERSE_PROTOCOL.md), each search targeted the recorded angle in radians and the measured norm of the residual update. The context ended at the measured layer output and included up to eight preceding outputs from the same prompt. The package uses the last vector as its anchor. Each call tested that vector and 32 noise candidates with seed 42. Acceptance required an angle error ≤ 0.05 rad and a relative magnitude error ≤ 0.10.

We ranked layers by mean sensitivity across all 20 prompts. For reverse confidence, we took the best accepted confidence per matched prompt and averaged those values within each layer. Layers without a match have no confidence rank. Each top quartile includes ranks 1–10 (39 divided by four, rounded up), including cutoff ties. All eight ranked reverse layers qualified.

### Top layers by sensitivity

| Rank | Layer | Mean sensitivity |
| ---: | ---: | ---: |
| 1 | 1 | 0.267590 |
| 2 | 2 | 0.266586 |
| 3 | 3 | 0.216203 |
| 4 | 6 | 0.191066 |
| 5 | 7 | 0.186044 |
| 6 | 5 | 0.179850 |
| 7 | 8 | 0.179602 |
| 8 | 4 | 0.177911 |
| 9 | 9 | 0.172108 |
| 10 | 10 | 0.161583 |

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

**The HOLD remains in effect.** The unrestricted [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed) has not been run. The earlier restricted affine comparison was separate. This analysis made no model edits.

## Edit Test — Open

**2026-12-07 · Held-out prompts · The agreement set did not outperform both controls.**

We tested the agreement set at zero-based layers **3, 4, 5, 9 and 10**. A change means the unique highest-logit token immediately after the prompt differed from the unmodified model’s prediction. All conditions used the same 20 fresh prompts, one for each original task type.

| Condition | Layers | Next token changed | Unchanged |
| --- | --- | ---: | ---: |
| Agreement rotation | 3, 4, 5, 9, 10 | 0/20 (0%) | 20/20 |
| Same-position ablation | 3, 4, 5, 9, 10 | 1/20 (5%) | 19/20 |
| Random rotation | 20, 21, 27, 34, 38 | 0/20 (0%) | 20/20 |

The unmodified model predicted token 271 on all 20 prompts. The only change occurred on the proverb prompt `e09`, where ablation changed the top token from 271 to 21708.

The [preregistration](docs/PRE_REG_EDIT_TEST.md) required strictly more changes than each control. A tie fails that rule. The rotations cycled the first three attention output rows at each selected layer. Ablation zeroed those same rows. Each condition ran in a separate model process. The random control had no effect on the primary instance.

Both independent scorers agreed on all 80 top token IDs, all 60 change decisions and the comparison. [Raw token IDs, scores and per-prompt decisions](edit_test.json) are available for all four model states, including the unmodified reference.

**The HOLD remains until the preregistered criterion is met on held-out data.** This test measures next-token change. It does not establish correctness or the [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).

## Edit Test V2 — Open

**2026-12-07 · 20 prompts reused from V1**

| Condition | Zero-based layers | Next token changed |
| --- | --- | ---: |
| 16-row cycle | 3, 4, 5, 9, 10 | 0/20 (0%) |
| 1.5× scale | 3, 4, 5, 9, 10 | 0/20 (0%) |
| Isolated 1.5× random control | 20, 21, 27, 34, 38 | 0/20 (0%) |

**Neither comparison showed an increase.** The 16-row cycle tied the three-row result from V1 at 0/20. Agreement scaling tied random scaling, a difference of zero prompts.

Each condition ran in a separate process with a fresh model. All 20 unmodified logit vectors matched V1 byte for byte. Every edited logit vector differed from its unmodified counterpart, but token 271 remained the unique top prediction on every prompt in all four runs. Both scorers agreed on all 80 top token IDs and 60 change decisions. The prompts were held out from layer selection and had already been evaluated in V1.

We used V1’s native full- and linear-attention output projections. The literal 16-cycle is orthogonal with determinant −1, so it reverses orientation. V1’s three-cycle had determinant +1. Each scale condition multiplied the first 16 rows’ Q8_0 block scales by 1.5 with one binary16 rounding step. Signed codes stayed fixed. The maximum absolute coefficient error from rounding was about 0.000242 in each scale condition.

The [V2 preregistration](docs/PRE_REG_EDIT_TEST_V2.md) and [raw comparison](edit_test_v2.json) record the decision rules, per-prompt predictions and rounding checks. The larger cycle did not exceed V1, so the criterion was not met. **The HOLD remains until the preregistered criterion is met.** Next-token changes alone do not establish correctness or satisfy the [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).

## Edit Test V3 — Open

**2026-12-07 · The targeted update did not outperform both controls.**

| Condition | Zero-based layers | Next token changed | Unchanged |
| --- | --- | ---: | ---: |
| Targeted rank-one update | 3, 4, 5, 9, 10 | 0/20 (0%) | 20/20 |
| Direction ablation | 3, 4, 5, 9, 10 | 1/20 (5%) | 19/20 |
| Isolated random placement | 20, 21, 27, 34, 38 | 17/20 (85%) | 3/20 |

The unmodified and targeted runs predicted token 271 (two newlines) on all 20 prompts. Ablation changed only `e09`, to token 321. Random placement kept token 271 on `e08`, `e14` and `e20`. Of its 17 changes, 13 were to token 198 (one newline). All token-ID changes counted, including whitespace.

The [preregistered rule](docs/PRE_REG_EDIT_TEST_V3.md) required strictly more changed predictions than each control. Both independent scorers agreed on all 80 top token IDs and all 60 paired change decisions. The same 20 prompts were held out from layer selection and used in V1 and V2. The fresh reference reproduced every original logit vector byte for byte.

We recovered the highest-confidence accepted input direction at each agreement layer by replaying the frozen reverse search. At the final prompt token, the targeted condition amplified that component until the local residual update had four times its original norm. Ablation removed the component. The random control transferred the same five directions in order to the V1 random layers. Each condition ran in its own process with read-only weights.

All 200 amplification checks and 100 ablation checks met the frozen tolerances after float32 readback. The maximum absolute error in the 4× ratio was 4.42e-08. The largest remaining ablated projection was 9.72e-09 of the original local update norm. The [raw comparison](edit_test_v3.json) includes per-prompt token IDs, direction provenance and site-level checks.

**The HOLD remains until the preregistered criterion is met on held-out prompts.** This test measures token change. It does not establish correctness or satisfy the [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).
