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

## Effect Ranking Test — Open

**2026-12-07 · The effect-ranked layers outperformed both controls.** The [preregistration](docs/PRE_REG_EFFECT_RANKING.md) required strictly more next-token changes than each control on 20 fresh test prompts. A change is a different unique top token ID from the unmodified reference, including whitespace.

| Test condition | Zero-based layers in application order | Changed | Unchanged |
| --- | --- | ---: | ---: |
| Effect ranking | 19, 21, 33, 36, 39 | 20/20 | 0/20 |
| Dual-ranking agreement | 3, 4, 5, 9, 10 | 2/20 | 18/20 |
| Random placement | 1, 8, 20, 30, 35 | 5/20 | 15/20 |

The effect-ranked layers changed **18 more predictions** than the dual-ranking layers and **15 more** than the random layers. Of the 20 new top tokens, 18 were a single space (ID 220), one was a newline (ID 198) and one was ` numbers` (ID 4947, with a leading space). On 18 prompts both the original and new top tokens consisted entirely of whitespace.

Each test condition and the reference ran in a separate process. Each intervention paired the five V3 directions in source order with ascending destination layers and multiplied each local update norm by four.

### Single-layer ranking

The [selection commit](https://github.com/jacksonjp0311-gif/pallium/commit/f1fda5c765d30b06b3c40752ac1cfd3718f79e8b) froze the top five in rank order before any test prefill. They were **39 (38/40), 36 (36/40), 33 (19/40), 19 (18/40), 21 (16/40)**. Layers 21 and 37 tied for fifth at 16/40. The lower-index rule selected 21. The random draw excluded both fixed sets.

Each block was tested alone on the same 40 ranking prompts with eight prompts per recovered direction. The 40 ranking prompts, 20 test prompts and prior edit prompts were disjoint. Counts below are out of 40.

| Layer | Changes | Layer | Changes | Layer | Changes | Layer | Changes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 10 | 11 | 20 | 4 | 30 | 6 |
| 1 | 2 | 11 | 11 | 21 | 16 | 31 | 4 |
| 2 | 2 | 12 | 10 | 22 | 15 | 32 | 7 |
| 3 | 2 | 13 | 13 | 23 | 3 | 33 | 19 |
| 4 | 3 | 14 | 2 | 24 | 12 | 34 | 4 |
| 5 | 7 | 15 | 14 | 25 | 15 | 35 | 2 |
| 6 | 5 | 16 | 5 | 26 | 13 | 36 | 36 |
| 7 | 5 | 17 | 10 | 27 | 3 | 37 | 16 |
| 8 | 5 | 18 | 14 | 28 | 10 | 38 | 8 |
| 9 | 4 | 19 | 18 | 29 | 8 | 39 | 38 |

Both independent scorers agreed on all 1,640 ranking token IDs and 1,600 change decisions, all 80 test token IDs and 60 change decisions, the full ranking and the strict comparison. The [raw comparison](effect_ranking_test.json) includes prompt-level predictions, both scorers’ decisions, logit hashes and intervention checks.

Both scorers confirmed the preregistered token-change criterion on the held-out set. **The paper’s HOLD remains until the Section 4 criterion is met on held-out data.** This test did not measure correctness or exclude an equal-budget value-space edit as required by [Section 4](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).

## Effect Ranking Test V2 — Open

**2026-12-07 · The effect-ranked layers did not outperform both controls.** On 20 new held-out prompts, all 20 effect-ranked changes produced pure whitespace. The effect-ranked set tied the dual-ranking set at zero qualifying changes and had eight fewer than random placement.

| Condition | Zero-based layers in application order | Non-whitespace changes | All changes | Changes to pure whitespace |
| --- | --- | ---: | ---: | ---: |
| Frozen effect ranking | 19, 21, 33, 36, 39 | 0/20 | 20/20 | 20/20 |
| Dual-ranking agreement | 3, 4, 5, 9, 10 | 0/20 | 0/20 | 0/20 |
| Random placement | 22, 25, 27, 28, 38 | 8/20 | 14/20 | 6/20 |

The unmodified model predicted two newlines (ID 271) on every prompt. The effect-ranked update changed that prediction to a single space (ID 220) on 19 prompts and a single newline (ID 198) on `w04`. The eight qualifying random changes were five instances of “ In”, one “?”, one “ equals” and one “ Write”. A leading space followed by text qualifies under the [preregistered rule](docs/PRE_REG_EFFECT_RANKING_V2.md).

We reused the five V3 directions, the frozen effect ranking and the fourfold rank-one update. The reference and three conditions ran in separate processes. All 300 intervention sites passed the preregistered checks. Both independent scorers agreed on all 80 top token IDs, decoded pieces and whitespace classifications, all 60 raw change decisions, all 60 non-whitespace change decisions and the strict comparison. The [raw comparison](effect_ranking_test_v2.json) records the predictions and decisions for each prompt.

**The preregistered criterion was not met. The HOLD remains until that criterion is met on held-out data.** This test did not assess correctness or establish the [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).

## Non-Whitespace Ranking Test — Open

**2026-12-07 · The non-whitespace ranking outperformed both controls.** The [preregistration](docs/PRE_REG_NONWS_RANKING.md) required strictly more qualifying changes than each control on the same 20 new prompts. A tie with either control fails.

| Test condition | Zero-based layers in application order | Non-whitespace changes | All changes | Changes to pure whitespace |
| --- | --- | ---: | ---: | ---: |
| Non-whitespace ranking | 11, 15, 21, 22, 36 | 13/20 | 18/20 | 5/20 |
| Prior effect ranking | 19, 21, 33, 36, 39 | 3/20 | 20/20 | 17/20 |
| Random placement | 4, 20, 23, 25, 28 | 5/20 | 14/20 | 9/20 |

The non-whitespace ranking produced **10 more qualifying changes** than the prior effect ranking and **8 more** than random placement. Its 13 qualifying predictions comprised five equals signs with a leading space, three periods, two instances of the digit 1 and one each of “ equals”, “ usually” and “ and”. Punctuation and symbols count under the frozen definition.

A change required a different top token ID from the fresh unmodified reference. As in V2, the qualifying count excludes changes to tokens made entirely of spaces, line feeds or tabs. A leading space followed by text qualifies. Each condition and the reference ran in a separate model process. All three interventions used the same five V3 directions in source order, paired with ascending destination layers.

### Single-layer non-whitespace counts

The [selection commit](https://github.com/jacksonjp0311-gif/pallium/commit/866e5bf2f929ae14e687be2a598922b15df6669f) froze the top five before any test prefill. In rank order, they were **36 (16/40), 15 (15/40), 22 (15/40), 11 (14/40), 21 (14/40)**.

The lower-index rule ordered the two ties within the top five. Layers 21 and 36 also belonged to the prior effect control.

Each block was tested alone on the same 40 ranking prompts. Each recovered direction was used on eight prompts with the same assignment across all blocks. The ranking and test prompts were disjoint from each other and all earlier sets. Each cell below gives the qualifying count out of 40.

| Layer | Changes | Layer | Changes | Layer | Changes | Layer | Changes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 10 | 8 | 20 | 5 | 30 | 10 |
| 1 | 1 | 11 | 14 | 21 | 14 | 31 | 8 |
| 2 | 1 | 12 | 5 | 22 | 15 | 32 | 6 |
| 3 | 0 | 13 | 11 | 23 | 8 | 33 | 5 |
| 4 | 1 | 14 | 0 | 24 | 11 | 34 | 7 |
| 5 | 2 | 15 | 15 | 25 | 6 | 35 | 5 |
| 6 | 2 | 16 | 6 | 26 | 4 | 36 | 16 |
| 7 | 1 | 17 | 7 | 27 | 2 | 37 | 7 |
| 8 | 3 | 18 | 12 | 28 | 8 | 38 | 4 |
| 9 | 0 | 19 | 11 | 29 | 7 | 39 | 11 |

Both independent scorers agreed on all 1,640 ranking and 80 test token IDs, decoded bytes and whitespace flags. They agreed on the raw and qualifying decisions for all 1,600 ranking and 60 test comparisons, the full ranking and the strict comparison. All 1,900 intervention checks passed. The [raw ranking and comparison](nonws_ranking_test.json) includes per-prompt results and logit hashes.

The preregistered non-whitespace criterion was **met** on the held-out set. **The paper’s HOLD remains until the Section 4 criterion is met on held-out data.** This test did not assess correctness or establish the [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).

## Triadic Angular Ranking Test — Open

**2026-12-08 · The triadic selection did not outperform both controls.** The [preregistered comparison](docs/PRE_REG_TRIADIC_ANGULAR.md) required strictly more non-punctuation changes than each control on 20 new held-out prompts. A tie with either control fails.

| Test condition | Zero-based destinations | Non-punctuation | Non-whitespace | All changes |
| --- | --- | ---: | ---: | ---: |
| Triadic angular | 3, 4, 5, 9, 19 | 0/20 | 0/20 | 1/20 |
| Prior non-whitespace positions | 11, 15, 21, 22, 36 | 0/20 | 1/20 | 11/20 |
| Random placement | 2, 8, 14, 29, 39 | 1/20 | 4/20 | 4/20 |

The only triadic change, on `z19`, replaced one newline with two. The prior placement’s one non-whitespace change was a double quote with a leading space. Random placement produced two question marks, an equals sign with a leading space and the word “equals” with a leading space. Only the last of these, on `z03`, qualified.

All counts compare the unique top token ID with the fresh unmodified reference. The primary count excludes tokens made solely of spaces, line feeds, tabs or punctuation, including an equals sign preceded by a space. Each arm ran in a fresh process. All three interventions applied the same five selected directions in ascending source order to ascending destinations at 4× the live local update norm. The prior control retained its five positions and received the current vectors.

### Eligible layers and scores

Only **8 of 40** layers had accepted layer-specific reverse matches. Exact replay recovered the winners at 11, 12 and 19 and reproduced the five saved vectors at 3, 4, 5, 9 and 10 byte for byte. Layer 0 had no input pair in the original search. Layers 1–2, 6–8, 13–18 and 20–39 had no accepted matches. Scores for those 32 layers are undefined. They were excluded from ranking.

The [selection commit](https://github.com/jacksonjp0311-gif/pallium/commit/b07b67274a7afc3b8ad2d6894bc756590c0ae93d) froze the top five in rank order **19, 3, 4, 5, 9** and the random draw before any test prefill.

Only layer 19 had a nonzero product (1.0). Six layers had zero qualifying changes in the fixed 4× pass. Layer 4 had one qualifying change and a normalized angular score of zero. The seven zero products tied, so the preregistered lower-index rule selected 3, 4, 5 and 9 for the remaining four places.

The ranking run began December 7 and finished December 8 in the original process. Each eligible layer used its own direction on the same 40 ranking prompts. A is the normalized non-whitespace count at 4×. B rewards a lower first factor with any non-whitespace change across the 40 prompts in a separate sweep at 1.25×, 1.5×, 2×, 3× and 4×. A dash indicates no observed change on that grid. C rewards a lower mean absolute cosine against the seven other directions. We multiplied the three normalized scores before rounding and broke ties by lower layer index.

| Rank | Layer | Count at 4× | First factor | Mean absolute cosine | A | B | C | Product |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 19 | 2/40 | 1.25× | 0.318428 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| 2 | 3 | 0/40 | — | 0.557803 | 0.000000 | 0.000000 | 0.073949 | 0.000000 |
| 3 | 4 | 1/40 | 1.25× | 0.576919 | 0.500000 | 1.000000 | 0.000000 | 0.000000 |
| 4 | 5 | 0/40 | 1.25× | 0.495412 | 0.000000 | 1.000000 | 0.315318 | 0.000000 |
| 5 | 9 | 0/40 | 1.25× | 0.443548 | 0.000000 | 1.000000 | 0.515957 | 0.000000 |
| 6 | 10 | 0/40 | 1.25× | 0.518139 | 0.000000 | 1.000000 | 0.227397 | 0.000000 |
| 7 | 11 | 0/40 | 1.25× | 0.532788 | 0.000000 | 1.000000 | 0.170724 | 0.000000 |
| 8 | 12 | 0/40 | 1.5× | 0.515720 | 0.000000 | 0.000000 | 0.236755 | 0.000000 |

The [raw results](triadic_angular_ranking_test.json) include all 64 pairwise absolute cosines, unrounded scores, sweep counts and individual predictions. Independent calculation of the matrix agreed within 10⁻¹². The separate 4× passes agreed on 320/320 top IDs. Both scorers agreed on all 1,960 ranking and 80 test IDs, decoded bytes and classifications, all 1,920 ranking and 60 test change comparisons, the first observed factors and the strict test comparison. All 2,220 intervention checks passed.

The preregistered non-punctuation criterion was **not met** on the held-out set. **The HOLD remains until the preregistered criterion is met on held-out data.** This experiment did not assess correctness or establish the [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).

## Direction Density Ranking Test — Open

**2026-12-08 · Stopped before ranking.** The [preregistered test](docs/PRE_REG_DIRECTION_DENSITY.md) required at least 16 accepted layers. The original rule accepted **8/40 (20%)** at layers **3, 4, 5, 9, 10, 11, 12 and 19**. No single rule accounted for the required 21 layers, so no relaxation or second recovery ran. The final density remained **8/40**.

The replay used p01–p20 and all 800 verified captures. It reproduced all 969 accepted candidates across 32 of 780 prompt-layer pairs and all eight winning directions byte for byte. The angle tolerance was 0.05 radians and the relative magnitude tolerance was 0.10.

| Decision | Layers | Count | Prompts with candidates per layer |
| --- | --- | ---: | ---: |
| Accepted | 3, 4, 5, 9, 10, 11, 12, 19 | 8 | 20 |
| Rejected, magnitude primary | 8, 15, 20 | 3 | 20 |
| Rejected, angle primary | None | 0 | — |
| Rejected, every candidate failed both checks | 1, 2, 6, 7, 13, 14, 16–18, 21–39 | 28 | 20 |
| Unavailable, no incoming pair | 0 | 1 | 0 |

At layers 8, 15 and 20, respectively, 1, 2 and 1 prompts had a candidate that failed only magnitude. None had a candidate that failed only angle. The other 28 rejected layers had no single-rule misses. The search has no sign-flip test, separate magnitude floor or cross-prompt consistency check. The [raw audit](direction_density_ranking_test.json) records prompt counts, per-layer decisions and both errors for each of the 25,740 candidates.

No scores, products, top five or random positions were computed. The 20 reserved prompts were unused. DENSITY, NONWS and RANDOM have no raw, non-whitespace or non-punctuation counts. The comparison against both controls was **not evaluated**.

**The HOLD remains until the preregistered criterion is met on held-out data.** This audit did not run or establish the [Section 4 control](PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed).
