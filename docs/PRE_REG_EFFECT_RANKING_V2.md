# Effect Ranking Test V2 — Open

**2026-12-07 · Frozen before any V2 evaluation prefill**

## Decision rule

On the 20 new prompts below, require EFFECT to produce **strictly more non-whitespace next-token changes than both DUAL and RANDOM**, confirmed independently by both scorers. A tie with either control fails. Report all raw changes separately. No reselection, redraws, tuning, exclusions, retries of evaluated conditions or changes to the metric after observing outputs.

A raw change means that the unique top token ID immediately after the prompt differs from that prompt’s fresh unmodified BASE top ID. Count a non-whitespace change only when the ID changed **and the new token is not pure whitespace**. Inspect the complete decoded piece without stripping leading spaces, skipping over tokens, or generating another token. A pure whitespace piece is a nonempty sequence made exclusively of ASCII space (0x20), newline (LF, 0x0A) or tab (0x09), including repetitions and mixtures. A space followed by text qualifies if the ID changed. Do not extend this set to other Unicode whitespace. The old token’s whitespace status has no bearing on eligibility. Record exact bytes in hex. Stop adjudication on an empty or unavailable piece.

**Open. The HOLD remains until the preregistered criterion is met on held-out data.** This is a test of token change alone. [Section 4](../PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed) separately requires correctness and an equal-budget value-space comparison.

## Fixed placements

Keep the [original selection](https://github.com/jacksonjp0311-gif/pallium/commit/f1fda5c765d30b06b3c40752ac1cfd3718f79e8b) in rank order 39, 36, 33, 19, 21. Do not rerank. Apply the five [V3 directions](PRE_REG_EDIT_TEST_V3.md) in source order **3, 4, 5, 9, 10**, paired with ascending zero-based destinations as in the [first effect test](PRE_REG_EFFECT_RANKING.md). Verify the original 8,192-component float64 vectors against the [recovery hashes](../edit_test_v3.json). No new reverse search or model weight changes.

| Process order | Arm | Destination layers in application order |
| ---: | --- | --- |
| 1 | BASE | Unmodified reference |
| 2 | EFFECT | 19, 21, 33, 36, 39 |
| 3 | DUAL | 3, 4, 5, 9, 10 |
| 4 | RANDOM | 22, 25, 27, 28, 38 |

For a new reproducible random draw, exclude both fixed sets from 0–39. Sort the remaining indices by ascending SHA-256 of ASCII `pallium-effect-v2/{seed}/{i}`, breaking ties by lower index. Use unpadded decimal i and the LF-normalized [rankings.json](../rankings.json) SHA-256 `c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c` as seed. The first five without replacement are 38, 22, 27, 28, 25.

## Intervention and evaluation

Reuse the prior callback executable. At each selected block’s final prompt position, read live input x and native residual output y before the local edit. For d = y − x and unit direction u, compute a = uᵀd, b = sign(a)√(a² + 15‖d‖²) and write y′ = y + (b − a)u. The rank-one update multiplies the local update norm by four, propagating prior interventions. Use float64 arithmetic, one float32 write, exact readback and the prior 0.00001 bounds on absolute norm-ratio error and off-direction change relative to ‖d‖. Save all 300 input, pre-edit and post-edit triples. Stop on failed checks, zero norm or projection, nonfinite values or missing sites.

Run four separate fresh model processes with the same [Qwen4 GGUF shards](../model-sha256.txt), llama.cpp b12977 Vulkan, 99 GPU layers requested, Flash Attention enabled, context 512 and batch and microbatch 128. Reset memory and positions for every prompt. Use file order and plain text with model special tokens enabled, special-token parsing disabled and no chat template. Require matching input tokens across all arms.

Read all 248,320 native float32 logits per prompt and arm. The primary scorer uses NumPy and llama.cpp `llama_token_to_piece` with zero left stripping and special pieces enabled. The independent scorer reads the binary arrays with the Python standard library and decodes the GGUF vocabulary directly. Run in separate environments without exchanging decisions. Require agreement on all 80 unique top IDs, decoded bytes and whitespace classifications, both sets of 60 paired decisions, all totals and the strict comparison. Stop adjudication on missing or nonfinite data, tied maxima or disagreements.

## Held-out prompts

One new prompt per original task type. Verify disjointness after case folding and whitespace normalization against p01–p20, e01–e20 from Edit Tests V1–V3, r01–r40 and t01–t20 from the first effect test.

| ID | Prompt |
| --- | --- |
| w01 | What is the capital of Finland? |
| w02 | Translate "good afternoon" into Portuguese. |
| w03 | What is 27 times 6? |
| w04 | Write a haiku about a snowy bridge. |
| w05 | Name the planet farthest from the Sun. |
| w06 | Give a synonym for "gentle". |
| w07 | Write a Python expression that returns the largest number in a list named scores. |
| w08 | Classify an eagle as a bird, mammal, or reptile. |
| w09 | Complete the proverb "All that glitters is not ___." |
| w10 | Describe the sound of waves on pebbles in one sentence. |
| w11 | Alphabetize these words: oak, ash, elm. |
| w12 | What instrument measures rainfall? |
| w13 | Rewrite "The tailor fixed the jacket" in the passive voice. |
| w14 | Suggest a name for a flower shop near a lake. |
| w15 | Convert 4500 grams to kilograms. |
| w16 | What color do blue and white paint make when mixed? |
| w17 | Return the first five positive multiples of four as a JSON array. |
| w18 | Write a polite invitation to a pottery class in one sentence. |
| w19 | Extract the date from "The parade begins on September 15." |
| w20 | Give the plural form of "ox". |

## Frozen inputs

| File | SHA-256 |
| --- | --- |
| test/items.json | `833884c7140ecaa919fd09e8e274e91e5276de8d8354c96e5763018fc4d97b46` |
| placement.json | `3d85248416d117a7a6987a1faa69808871c1b7d3f06f9561dc6e927e2c1bce29` |
| directions.json | `4fee1c286ff23ffeba6cb77203babc85ac6b47f204e7e469cc77cbea28b07ac2` |
| build/capture.cpp | `ea9a9ad88a4c103aaf71942991abb0a74c7c44e786548186b0fe2a4ad7dbf088` |
| build/capture.exe | `04cb7f187a0d3eab6759f2b25e3c83a71c111041f5073330dc7692701d223813` |
| run.py | `73655f5aa2177f4cbec9c805c61d875d5e1107981a2d9f572c9159e98fba728b` |
| verify.py | `8d960dcdcb9bff050fd1a998b7f588494310ca459fd013db0a2fe3895d312315` |
| primary.py | `61f69ff1cc13a875baf91684e49e8a65c30b210b077321108626fabb2cf72590` |
| decoder/capture.cpp | `c60b212224be540292c566cc103bdbc124fb4ff84f277be1878c6b4a476ac549` |
| decoder/capture.exe | `8f7d01ccc284d1feaec27ee393cacfd0ef779baaaa29748ccc62b23487c793e6` |
| ../effect2-second.py | `a7ea328a49e3c318489adcc6a06f5718b5e1ac8a236c7906ccdf79fed924ede5` |
