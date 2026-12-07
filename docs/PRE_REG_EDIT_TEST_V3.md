# Edit Test V3 — Open

**2026-12-07 · Frozen before any V3 edit or evaluation prefill**

## Decision rule

The [agreement set](../rankings.json) is fixed at zero-based layers **3, 4, 5, 9, 10**. Test whether the direction-targeted update changes the model's unique highest-logit next token on **strictly more prompts than each of** direction ablation and random placement. Both independent scorers must confirm this on the same 20 items. A tie with either control fails. No threshold adjustment, tuning, redrawing or outcome-based exclusion is permitted. Prior null results do not count as V3 evidence.

**Open. The HOLD remains until the preregistered criterion is met.** The [Section 4 control](../PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed) separately requires correctness and an equal-budget comparison in value space. V3 measures change alone.

## Direction recovery and control placement

Recover directions only from the original ranking prompts p01–p20. Replay the [frozen search](REVERSE_PROTOCOL.md) using the 800 hash-verified float32 captures and NumPy 2.5.4. Use the saved angle and update magnitude, up to eight preceding residuals ending at the current output, 0.05 rad and 0.10 relative magnitude tolerances. Reset the default NumPy generator to seed 42 for each call. Index the unperturbed output as 0 and its 32 noisy candidates as 1–32. Require exact agreement with every stored accepted confidence and angle. The package searches for candidate input residuals. Use the full reconstructed input candidate divided by its Euclidean norm as the direction, keeping all 8,192 coordinates in native order.

For each agreement layer choose the maximum accepted confidence across prompts, breaking ties by original prompt order then candidate index. The draw for the position control is the [V1 random sample](PRE_REG_EDIT_TEST.md#random-control-and-isolation), also used in V2. Hold the five directions fixed and transfer them in increasing layer order to the five disjoint random layers. Only layers 11, 12 and 19 outside the agreement set had accepted matches. No additional direction search or substitution is allowed.

| Agreement layer | Source prompt | Candidate | Confidence | Random destination |
| ---: | --- | ---: | ---: | ---: |
| 3 | p12 | 6 | 0.9098126754683313 | 20 |
| 4 | p12 | 6 | 0.8955407161403819 | 21 |
| 5 | p06 | 30 | 0.9988850461430023 | 27 |
| 9 | p03 | 8 | 0.9979727430883758 | 34 |
| 10 | p16 | 10 | 0.9965903724627836 | 38 |

## Intervention

Apply the rank-one operator in residual space at the final prompt token. Leave all model weights and other token positions untouched. In the native llama.cpp evaluation callback, read the preceding block's outgoing residual $x$ and the selected block's output $y$ before the local edit. Use the live incoming state, including any earlier interventions. Define the original local update $d=y-x$, unit direction $u$, rank-one projector $P=uu^T$, and projection $a=u^T d$. The fourfold target applies to the **update norm** at each site on each prompt.

| Order | Condition | Intervention |
| ---: | --- | --- |
| 1 | BASE | Unmodified reference |
| 2 | TARGETED | Amplify the direction at layers 3, 4, 5, 9, 10 |
| 3 | ABLATION | Remove that same direction's contribution at those same layers |
| 4 | RANDOM | Apply the identical amplification rule at layers 20, 21, 27, 34, 38 using the table above |

For amplification add a scaled outer product to the identity, $d'=(I+\lambda P)d$, where $\lambda=\sqrt{1+15\lVert d\rVert_2^2/a^2}-1$. Equivalently, compute the new projection $b=\operatorname{sign}(a)\sqrt{a^2+15\lVert d\rVert_2^2}$ and write $y'=y+(b-a)u$. This preserves the perpendicular component and gives $\lVert d'\rVert_2=4\lVert d\rVert_2$. The gain depends only on the live update and fixed direction. This is an activation intervention with a per-instance gain. For ablation use $b=0$, giving $d'=(I-P)d$.

Compute in float64, store once in native float32, verify exact readback and propagate the edited output to the next block. Save input, pre-edit output and post-edit output for each intervention. Require absolute error at most $10^{-5}$ in the fourfold norm ratio, absolute ablated projection at most $10^{-5}\lVert d\rVert_2$, and off-direction change at most $10^{-5}\lVert d\rVert_2$ after rounding. Stop on failed checks, missing sites, zero update norm, zero amplification projection or nonfinite values.

## Evaluation and records

Use [the exact V1 prompt array](PRE_REG_EDIT_TEST.md#held-out-prompts-and-readout), e01–e20 in order. These prompts were held out from layer selection and already evaluated in V1 and V2. Run the original Qwen4-35B-A3B-Q4_K_M [shards](../model-sha256.txt) with llama.cpp b12977 on Vulkan, 99 GPU layers requested, Flash Attention enabled, context 512, batch and microbatch 128. Use separate fresh processes with identical capture requests. Clear memory and reset positions for each prefill. Enable model special tokens and disable special-token parsing. Use plain text, no template, no generation and no whitespace skipping.

Score the full 248,320 native float32 logits immediately after each prompt. Count a change only if the unique top token ID differs from that prompt's fresh BASE prediction. Verify BASE token IDs against the earlier unmodified model. Require 80 outputs, identical tokenization and 60 paired decisions. The two scorers run independently in separate Python environments and must agree on IDs, changes, totals and strict comparisons. Stop adjudication on missing outputs, top-token ties or disagreements. Do not retry an evaluated condition.

| Frozen input | SHA-256 |
| --- | --- |
| Rankings, LF | `c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c` |
| V1 prompt array | `e788597b5a88b48f97cd6d536ad6f110734e7e585d848684ceb329ff746bfe86` |
| Recovery script | `9ee627a5c3074ed64ced05b86e25e26677ab690c591274e2d3a6f81ca7aaf5db` |
| Direction record including vector hashes | `4fee1c286ff23ffeba6cb77203babc85ac6b47f204e7e469cc77cbea28b07ac2` |
| Primary scorer | `267b4e8a31126bc3bb9389937473b6d217232623c70420cb62adc19bbd096f5b` |
| Independent scorer | `e8e35568d2434d32b9d3cdd97151685a200295fa7b8fd295b23c7789316b76ad` |
