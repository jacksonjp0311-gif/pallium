# Non-Whitespace Ranking Test — Open

**2026-12-07 · Frozen before ranking and test inference**

## Question and criterion

Does ranking single blocks by changes to non-whitespace next tokens identify five layers that jointly produce more such changes on new prompts than either control? On the 20 test prompts require **NONWS > EFFECT and NONWS > RANDOM** in qualifying counts, confirmed by two independent scorers. A tie with either control fails. Keep raw change counts for reference only. No reranking, redraws, adjustment of the definition, prompt exclusions or retries of evaluated conditions.

**Open. The HOLD remains until the preregistered criterion is met on held-out data.** This experiment measures token change. The [Section 4 control](../PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed) separately requires correctness and an equal-budget comparison in value space.

## Readout

Use the [V2 definition](PRE_REG_EFFECT_RANKING_V2.md) in both phases. A raw change means a different unique maximum-logit token ID from the same prompt’s fresh unmodified BASE. Count a non-whitespace change only when the ID changes and the **new** decoded piece is not pure whitespace. A pure whitespace token consists exclusively of one or more ASCII spaces (0x20), newlines (LF, 0x0A) or tabs (0x09), including mixtures and repetitions. A leading space followed by text qualifies if the ID changes. Preserve all bytes. Do not skip, trim, sample or generate further tokens. Stop adjudication for empty or unavailable pieces, missing or nonfinite data, tied token maxima or scorer disagreement.

Use NumPy with llama.cpp `llama_token_to_piece` (zero left stripping, special pieces enabled) and a separately implemented standard-library NPY reader with direct GGUF vocabulary decoding. The two processes use separate Python environments and cannot exchange decisions. Verify every ID, piece byte sequence, whitespace flag, raw and qualifying change, count, ranking and strict comparison. Require all 1,640 ranking and 80 test logit vectors, each with 248,320 float32 values. Require identical tokenization across the arms within each phase.

## Fixed directions and intervention

Reuse the five [V3 vectors](../edit_test_v3.json) in source order **3, 4, 5, 9, 10**. Check the stored SHA-256 of each 8,192-coordinate float64 vector. No new reverse search, fitting or model weight changes. Retain the [first effect test](PRE_REG_EFFECT_RANKING.md) callback and fourfold rank-one update. Only the test arm labels and placement guard change in the native helper.

For each selected block, take x from the live preceding residual (native `hc_init` for block 0) and y from the native `l_last` output before this edit. Use the final prompt position only, including the cropped last block. With unit direction u and d = y − x, compute a = uᵀd, b = sign(a)√(a² + 15‖d‖²) and write y′ = y + (b − a)u. Earlier edits propagate. Compute in float64, write once in float32, require exact device readback and save x, y and y′. Stop for missing sites, nonfinite values, zero norm or projection, absolute error above 0.00001 in the fourfold update-norm ratio or off-direction change above 0.00001‖d‖.

Run the same [Qwen4 GGUF](../model-sha256.txt) on llama.cpp b12977 Vulkan with 99 GPU layers requested, Flash Attention enabled, context 512, batch and microbatch 128. Use plain text in table order with model special tokens enabled and special-token parsing disabled. No chat template. Clear memory and reset positions before every prefill.

## Ranking and selection

1. Run a fresh BASE and each zero-based block 0–39 individually in ascending order on n01–n40. Reuse the ranking model with fresh prefills. Use one direction per prompt, identical across all blocks. Sort IDs by ascending SHA-256 of ASCII `pallium-nonws-source/{id}`, then ID. Cycle through the source order, eight prompts per vector. The assignment appears below.
2. Sort blocks by descending non-whitespace change count out of 40. Break ties by **lower layer index** alone. Select exactly the first five. Overlap with the prior effect ranking is allowed.
3. For RANDOM, exclude both selected sets from 0–39. Sort remaining indices by ascending SHA-256 of ASCII `pallium-nonws-v1/{seed}/{i}`, then index. Use unpadded decimal i and the LF-normalized [rankings.json](../rankings.json) SHA-256 `c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c` as seed. Take the first five without replacement.
4. **Commit the ranking, top five and random draw before any test prefill**, including BASE. Require that selection commit at test launch.

## Independent test processes

Run u01–u20 in four separate fresh model processes in the following order. Pair the five directions in source order with the five destinations in ascending index order for every edited arm. Rank order determines membership only.

| Arm | Destinations |
| --- | --- |
| BASE | Unmodified reference |
| NONWS | Five frozen non-whitespace-ranked layers |
| EFFECT | Prior effect control at 19, 21, 33, 36, 39 |
| RANDOM | Five other layers drawn as above |

## Held-out prompts

Use two ranking prompts and one test prompt per original task type. Verify all 60 new texts are mutually disjoint and distinct from the 170 earlier prompts after case folding and whitespace normalization. The earlier sets comprise the original measurement, V1–V3 edits, both prior effect studies and the arithmetic development and evaluation sets.

| Ranking ID | V3 source | Prompt |
| --- | ---: | --- |
| n01 | 3 | What is the capital of Chile? |
| n02 | 4 | Translate "good luck" into French. |
| n03 | 5 | What is 28 times 9? |
| n04 | 5 | Write a haiku about a sleepy village. |
| n05 | 4 | Which planet is the second closest to the Sun? |
| n06 | 4 | Give a synonym for "eager". |
| n07 | 3 | Write a Python expression that sorts a list named ages in ascending order. |
| n08 | 5 | Classify a sparrow as a reptile, bird, or mammal. |
| n09 | 9 | Complete the proverb "Look before you ___." |
| n10 | 10 | Describe the sound of dry leaves underfoot in one sentence. |
| n11 | 10 | Alphabetize these words: walnut, almond, pecan. |
| n12 | 4 | What instrument measures the depth of water using sound? |
| n13 | 3 | Rewrite "The pilot landed the plane" in the passive voice. |
| n14 | 5 | Suggest a name for a tea shop near a waterfall. |
| n15 | 5 | Convert 35 centimeters to millimeters. |
| n16 | 4 | What color do yellow and white paint make when mixed? |
| n17 | 3 | Return the first five positive multiples of six as a JSON array. |
| n18 | 4 | Write a polite invitation to a chess tournament in one sentence. |
| n19 | 5 | Extract the date from "The market closes on August 4." |
| n20 | 10 | Give the plural form of "wolf". |
| n21 | 9 | What is the capital of Vietnam? |
| n22 | 9 | Translate "happy birthday" into Spanish. |
| n23 | 5 | What is 32 times 7? |
| n24 | 3 | Write a haiku about a lantern at dusk. |
| n25 | 9 | Which planet is the third closest to the Sun? |
| n26 | 5 | Give a synonym for "ancient". |
| n27 | 9 | Write a Python expression that returns the smallest number in a list named prices. |
| n28 | 4 | Classify a whale as a fish, bird, or mammal. |
| n29 | 3 | Complete the proverb "Better late than ___." |
| n30 | 3 | Describe the taste of fresh mint in one sentence. |
| n31 | 9 | Alphabetize these words: kite, balloon, glider. |
| n32 | 10 | What instrument measures voltage? |
| n33 | 3 | Rewrite "The librarian arranged the books" in the passive voice. |
| n34 | 9 | Suggest a name for a restaurant overlooking a canyon. |
| n35 | 4 | Convert 72 inches to feet. |
| n36 | 9 | What color do green and white paint make when mixed? |
| n37 | 10 | Return the first five positive multiples of nine as a JSON array. |
| n38 | 10 | Write a polite invitation to a film screening in one sentence. |
| n39 | 10 | Extract the date from "The ferry departs on March 27." |
| n40 | 10 | Give the plural form of "leaf". |

| Test ID | Prompt |
| --- | --- |
| u01 | What is the capital of Austria? |
| u02 | Translate "excuse me" into Italian. |
| u03 | What is 26 times 8? |
| u04 | Write a haiku about a fountain at dawn. |
| u05 | Which planet is the seventh closest to the Sun? |
| u06 | Give a synonym for "joyful". |
| u07 | Write a Python expression that counts occurrences of zero in a list named nums. |
| u08 | Classify an alligator as a mammal, bird, or reptile. |
| u09 | Complete the proverb "Practice makes ___." |
| u10 | Describe the texture of rough bark in one sentence. |
| u11 | Alphabetize these words: coral, amber, jade. |
| u12 | What instrument measures the magnitude of electric resistance? |
| u13 | Rewrite "The courier delivered the parcel" in the passive voice. |
| u14 | Suggest a name for a music shop beside a park. |
| u15 | Convert 540 seconds to minutes. |
| u16 | What color do purple and white paint make when mixed? |
| u17 | Return the first five positive multiples of eight as a JSON array. |
| u18 | Write a polite invitation to a cooking lesson in one sentence. |
| u19 | Extract the date from "The fair opens on November 7." |
| u20 | Give the plural form of "knife". |

## Frozen input hashes

| File | SHA-256 |
| --- | --- |
| rank/items.json | `19e84a6903e675afe901acbba38c8fbe39820d40f8d2abc2cb1f0dbaf91df506` |
| test/items.json | `ea488fbd0b38961d1365cb36a4504e120d66ebe9a399f5dcc6ab43ea9a93e71b` |
| directions.json | `4fee1c286ff23ffeba6cb77203babc85ac6b47f204e7e469cc77cbea28b07ac2` |
| build/capture.cpp | `4e4a0f838c062310c7f6bf8152bba121fe34aacfba923449b297f7d55a911ceb` |
| build/capture.exe | `93ba37b5fd2a3098f9b4769d655f7b1cb089a2ea95bebd511ee565db8c926fde` |
| decoder/capture.cpp | `c60b212224be540292c566cc103bdbc124fb4ff84f277be1878c6b4a476ac549` |
| decoder/capture.exe | `8f7d01ccc284d1feaec27ee393cacfd0ef779baaaa29748ccc62b23487c793e6` |
| run.py | `c67e00ae40897dad545856672c11400080c788cdc13191deb6ac587b28d7f98b` |
| verify.py | `a862a3ce0f1f1227a4427b14ce26aa3e313fbe372f175f1375b38bd8ef40fe10` |
| primary.py | `24985d77f4aafcb43c9be8fc4de9ac2628bf96e059e1d82b2939bb11799a16dd` |
| ../nonws-second.py | `c56e3a2c0ff14895a8dbe9bc985ded107d6e0f56e2c3e29374bf62ba6e7db839` |
