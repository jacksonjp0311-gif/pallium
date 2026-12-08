# Direction Density Ranking Test — Open

**2026-12-08 · Preregistered before the rejection audit, any tolerance change or new model output**

## Decision

Can the frozen search supply a direction at **at least 16 of 40 layers**? If the final count is below 16, stop before scoring layers, selecting positions or running inference. Report the counts and the stop reason. Leave rankings, scores and held-out comparisons unmeasured.

If the gate opens, DENSITY must produce strictly more non-punctuation next-token changes on the same 20 fresh prompts than **each** of NONWS and RANDOM. Two independent scorers must confirm both strict comparisons. A tie fails. **Open. The HOLD remains until the preregistered criterion is met on held-out data.** This test concerns token changes. It cannot establish the separate [Section 4 control](../PAPER.md).

## Recovery and rejection audit

Use [p01–p20](../prompts.json) in order for both recovery and conditional ranking. These are the 20 original prompts that produced the [reverse candidates](../rankings.json). The later triadic prompts probed effects after recovery. Reuse of the recovery sample for selection is intentional. Reserve v01–v20 below exclusively for the final comparison.

Verify LF-normalized SHA-256 values for prompts.json (`4983da5d79580aa19035f2fbd84c001bd627b557961b9d567d4c1ffa45d602e3`) and rankings.json (`c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c`), its source hashes, NumPy version and all 800 [capture hashes](../capture-sha256.txt). Keep the historical [protocol](REVERSE_PROTOCOL.md), package defaults and prior results intact. Require exact replication of the saved matches and all eight winning directions before continuing.

- Report every zero-based layer 0–39. Layer 0 has no incoming pair in the original search and produces zero candidates. Keep it unavailable in the denominator. For each other layer i and prompt, take captures max(0, i−8) through i as context. Use the saved target angle and the verified magnitude from i−1 to i.
- Call the package search. Audit the identical candidate sequence against its returned matches. Candidate 0 is the output y. Candidates 1–32 are y plus independent Gaussian noise with standard deviation 0.02, resetting NumPy default_rng(42) per pair. Accept if both absolute angle error ≤ 0.05 radians and absolute magnitude error divided by max(target magnitude, 1e−8) ≤ 0.10. There is no independent magnitude floor, sign-flip or cross-prompt consistency test.
- Record candidate-producing prompt count, accepted prompt count, layer decision and reason. Record each candidate as passing both, failing only magnitude, failing only angle or failing both. Count distinct prompts with at least one candidate in each category. A prompt can appear in multiple categories.
- Accept a layer with any passing candidate. Choose the highest package confidence (1 − absolute angle error / active angle tolerance), breaking ties by earlier prompt then lower candidate index. Normalize the reconstructed input in float64. Do not impute missing directions.
- For a rejected layer, compare the number of prompts with a magnitude-only failure to the number with an angle-only failure. The larger count identifies the primary constraint. A positive tie is mixed. A zero tie means all candidates failed both. Neither tie nor missing input is attributed to a single rule. This counts opportunities for a single change to rescue a match without presuming that the change will suffice.

## One conditional relaxation

Freeze the baseline audit first. If a single constraint is primary for **at least 21 of all 40 layers**, double that tolerance once, leaving the other unchanged. Magnitude dominance gives relative tolerance **0.20** with angle **0.05 rad**. Angle dominance gives **0.10 rad** with magnitude **0.10**. These triggers are mutually exclusive. This prospective twofold step is fixed independently of how many directions it recovers.

If triggered, rerun the full search once with just that keyword argument changed, using identical inputs, candidates, attribution and selection. Use the resulting winners. Otherwise keep the original run and record that no relaxation occurred. No threshold sweep, second change or fallback. Apply the 16-layer gate to the final accepted set before computing any ranking.

## Conditional ranking and freeze

On p01–p20 take a fresh unmodified reference. Use each accepted layer alone with its own direction. Reset memory and positions for every prompt. Run in ascending layer order within each pass.

1. Count non-whitespace changes at 4× in a dedicated pass. Higher is better.
2. Separately run every factor in 1.25, 1.5, 2, 3, 4, including a second 4× pass. Record all counts. Onset is the smallest tested factor producing any non-whitespace change across the 20 prompts. Lower is better. No interpolation. No hit gives null onset and score zero.

Min-max normalize count as (x − min)/(max − min) and finite onset as (max − x)/(max − min) across accepted layers. Constant observed values receive 1. Missing onsets always receive 0. Multiply only these two scores at full precision. No angular or cosine term. Sort by descending product then lower layer index, including zero ties. **Commit all scores, the top five and random draw before any test prefill**, including the reference. No redraw, reselection, retries of evaluated conditions or exclusions.

## Conditional test and scoring

Use the [triadic runtime and intervention](PRE_REG_TRIADIC_ANGULAR.md) unchanged. Use the same Qwen4 GGUF, llama.cpp b12977 Vulkan, plain prompts and final-position rank-one update. For incoming x, live output y, d = y − x, unit direction u and a = uᵀd, write y′ = y + (sign(a)√(a² + (f² − 1)‖d‖²) − a)u. Propagate earlier edits. Retain the prior precision, readback and 0.00001 norm and direction checks. No weight edits.

Run BASE (unmodified), DENSITY (top five), NONWS (11, 15, 21, 22, 36) and RANDOM in separate fresh processes on v01–v20 in order. Use 4× at each edited site. Assign the same five selected directions in ascending source order to ascending destination indices in each arm. Allow DENSITY and NONWS to overlap. From layers 0–39 excluding their union take the first five by ascending SHA-256 of ASCII `pallium-density-v1/{seed}/{i}`, then lower index. Use the rankings.json hash above as seed and unpadded decimal i.

Compare unique maximum-logit token IDs with each prompt’s BASE. Raw requires a changed ID. Non-whitespace additionally excludes pieces made only of ASCII space, LF or tab. For non-punctuation also remove those whitespace bytes for the punctuation check and exclude any remainder made solely of ASCII string.punctuation or Unicode category P characters. This excludes single marks, equals signs, repetitions and mixtures. Keep original bytes, using UTF-8 with surrogate escape for classification.

Independently score every full logit vector with NumPy and llama.cpp token-to-piece decoding, and with a standard-library NPY reader and direct GGUF vocabulary decoding. Require identical input tokenization within phase, IDs, bytes, classifications, decisions, counts, onsets and comparisons. Stop on missing or nonfinite data, tied maxima, empty pieces, failed intervention checks or disagreement.

## Reserved test prompts

Verify disjointness from one another and all 290 original, arithmetic, edit, ranking and test prompts after case folding and whitespace normalization.

| ID | Prompt |
| --- | --- |
| v01 | What is the capital of Senegal? |
| v02 | Translate "safe travels" into Italian. |
| v03 | What is 42 times 5? |
| v04 | Write a haiku about a meadow at midnight. |
| v05 | Which planet has a moon named Triton? |
| v06 | Give a synonym for dim. |
| v07 | Write a Python expression for the second element of the list rows. |
| v08 | Classify a seal as a mammal, fish, or reptile. |
| v09 | Complete the proverb: Every cloud has a silver ___. |
| v10 | Describe the smell of fresh lemons in one sentence. |
| v11 | Alphabetize: slate, granite, marble. |
| v12 | What instrument measures air pressure in a tire? |
| v13 | Rewrite in the passive voice: The pianist played the sonata. |
| v14 | Suggest a name for a bakery beside a lighthouse. |
| v15 | Convert 9 yards to feet. |
| v16 | What color do blue and green paint make together? |
| v17 | Return the first five positive multiples of fourteen as a JSON array. |
| v18 | Write a polite invitation to an astronomy night. |
| v19 | Extract the date: The picnic takes place on July 23. |
| v20 | What is the plural of scarf? |
