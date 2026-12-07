# Edit Test V2 — Open

**2026-12-07 · Frozen before any V2 edit or prefill**

## Question and comparisons

On the same 20 prompts as [V1](PRE_REG_EDIT_TEST.md#held-out-prompts-and-readout), does cycling 16 output rows at the agreement layers change the next token more often than cycling three did? Does scaling these 16 rows at the agreement layers change more predictions than the same scaling at the randomly selected layers?

Count one change per prompt if the unique highest-logit token differs from the unmodified model's token on that prompt. Compare counts with denominator 20. Freeze the following decisions separately.

1. **Larger cycle.** Its count must strictly exceed the closed V1 three-row count of 0/20. A tie fails. The [V1 result](../edit_test.json) is a historical comparator only.
2. **Scale comparison.** Score agreement scaling against random scaling on the same prompts. Report a win only for a strictly higher count, a tie for equal counts and a loss for a lower count. Report both counts and their signed difference. Scaling cannot rescue a failed cycle comparison.

The requested criterion requires a strictly higher cycle count and a completed scale comparison. Report the scale outcome separately. Keep the result Open. The HOLD remains until the preregistered criterion is met. The distinct [Section 4 control](../PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed) requires correctness and a budget-matched exclusion test. V2 measures token change only.

## Sites, operators and isolation

Use zero-based indices. Freeze the [agreement set](../rankings.json) at **3, 4, 5, 9, 10**. Keep the [V1 random draw](PRE_REG_EDIT_TEST.md#random-control-and-isolation) fixed for comparability. Its order was 21, 27, 20, 38, 34, sampled without replacement from the other 34 measured layers. Verify the original digest ordering. No redraw or tuning.

| Run order | Layers | Operation on rows 0–15 at each site |
| --- | --- | --- |
| Unmodified reference | None | Read the original model |
| CYCLE16 | 3, 4, 5, 9, 10 | Move each complete packed row i to (i + 1) mod 16 |
| SCALE16 | 3, 4, 5, 9, 10 | Multiply by 1.5 using native Q8_0 storage |
| RANDOM_SCALE16 | 20, 21, 27, 34, 38 | Apply the identical 1.5 scaling in an isolated comparison process |

Use V1's native attention-output projection at each layer. The full-attention tensor is `blk.i.attn_output.weight` at layers 3 and 27. The corresponding linear-attention projection is `blk.i.ssm_out.weight` at the other listed layers. These are the same sites as V1. Each row has 4,096 coefficients in 128 Q8_0 blocks.

**Cycle convention.** Apply the literal 16-cycle with no sign flip. The permutation P changes only the orthogonal factor, since $PW=(PU)\Sigma V^\top$. It preserves singular values. Check $P^\top P=I$ and copy complete rows with scales and signed codes bit for bit. A 16-cycle has determinant −1. It qualifies under Pallium's orthogonality definition and reverses orientation, so it is not a proper determinant-+1 rotation. The V1 three-cycle had determinant +1.

**Scale convention.** For every selected Q8_0 block, multiply its binary16 scale by 1.5, then round once to binary16, nearest with ties to even. Keep the 32 signed codes unchanged. Verify the resulting scale bits and record the number of rounded scales and maximum absolute effective-coefficient error relative to exact 1.5×. Reject overflow and nonfinite values. Each intervention covers 5 × 16 × 4,096 = 327,680 coefficient positions. Record the actual changed count separately.

Start each run from the same [read-only GGUF shards](../model-sha256.txt), in a fresh process with private state. Exit before starting the next process. Reconstruct the original shard hash by reversing only the permitted prefixes in memory, compare every device prefix to the specified rows and verify matching input tokens across runs. Reject any unauthorized change. Do not run pilots or retry an evaluated condition.

## Prompts, readout and independent scoring

Use the exact UTF-8 V1 prompt array e01–e20 in file order, SHA-256 `e788597b5a88b48f97cd6d536ad6f110734e7e585d848684ceb329ff746bfe86`. These prompts were held out from layer selection and already evaluated in V1. They are reused for a paired comparison.

Use Qwen4-35B-A3B-Q4_K_M, llama.cpp b12977, Vulkan, 99 GPU layers requested, Flash Attention enabled, context 512, batch and microbatch 128. Use one fresh prefill per item with memory and positions reset. Enable model special tokens and disable special-token parsing. Use plain text without a chat template. Record the complete native float32 vector of 248,320 logits at the last prompt token. Do not generate, sample or skip whitespace.

Run two independent scorers in separate Python processes without reading each other's decisions. Both must agree on every maximum token ID, change indicator, count and comparison. Stop adjudication on a tied token maximum, missing record, nonfinite output, scorer disagreement or mismatch with the original reference token IDs. Preserve all per-prompt results. No changes to endpoints, draw, prompts or decision rules after execution begins.

| Frozen input | SHA-256 |
| --- | --- |
| V1 comparison, LF | `1cd325e39e3f1180dfc44eed8a185886a94657a235964372226878ad23aba414` |
| Rankings, LF | `c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c` |
| Primary scorer | `321720e566d7449a92190b8ad053d94144b006c789f5b8f0ca251ab88e836c4a` |
| Independent scorer | `af6592fe8e33e4e6ab1e3e56f4e61538d96bc68a0e8d255de88c8a40899d3e69` |
