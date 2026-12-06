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
