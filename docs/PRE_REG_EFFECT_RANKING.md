# Effect Ranking Test — Open

**2026-12-07 · Frozen before ranking or test inference**

## Question and decision

Do the five layers with the most single-layer next-token changes on 40 fresh prompts jointly change more predictions on 20 further prompts than **both** the fixed dual-ranking set and a random set? Require strictly more changes than each control on those same 20 items, confirmed by both independent scorers. A tie with either control fails. No reselection, substitution, prompt exclusions or threshold changes.

**Open. The HOLD remains until the preregistered criterion is met on held-out data.** This comparison measures token changes only. It cannot establish correctness or the [Section 4 control](../PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed). The prior agreement set is a comparator.

## Frozen intervention

Reuse the five exact [V3](PRE_REG_EDIT_TEST_V3.md) unit vectors from the [V3 recovery record](../edit_test_v3.json), ordered by source layers 3, 4, 5, 9, 10. Verify each little-endian float64 vector against its stored SHA-256. No reverse search, fitting or weight changes.

Apply the same rank-one update at the final prompt position only. With live input x, pre-edit output y, update d = y − x and unit vector u, set a = uᵀd, b = sign(a)√(a² + 15‖d‖²) and write y′ = y + (b − a)u. This multiplies the local update norm by four. Use all 8,192 coordinates, float64 arithmetic and one float32 write with exact readback. Take x from the preceding native `l_last` output (including any previous edit), or from the native wide `hc_init` tensor for block 0. Use the final token even when block 39 is cropped. Save x, y and y′. Stop on missing sites, nonfinite values, zero norm or projection, absolute norm-ratio error above 0.00001 or off-direction change above 0.00001‖d‖.

## Ranking and freeze

1. Run a fresh unmodified reference on r01–r40. Then test blocks 0–39 in ascending order, **one block per prefill**, on all 40 prompts in file order. Reuse the loaded ranking model with cleared memory and reset positions between every prefill.
2. V3 supplies five vectors for 40 destinations. Give every layer the same balanced schedule, eight prompts per vector. Sort ranking IDs by ascending SHA-256 of the ASCII string `pallium-effect-source/{id}`, breaking ties by ID. Assign the five sources cyclically in that order. The table specifies the resulting vector for each prompt. Each layer gets 40 decisions.
3. Sort by descending number of changed top IDs, breaking ties by **lower zero-based layer index**. Take exactly the first five. Commit the raw ranking, selected five and random draw on the analysis branch before any test prefill, including the test reference. Require that commit at test launch.
4. For the random arm exclude the union of the selected five and layers 3, 4, 5, 9, 10. Sort the remaining indices 0–39 by ascending SHA-256 of ASCII `pallium-effect-v1/{seed}/{i}`, breaking ties by index. Here i is unpadded decimal and seed is the lowercase LF-normalized [rankings.json](../rankings.json) SHA-256 `c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c`. Take the first five without replacement. No redraw.

## Test and scoring

Run t01–t20 in table order in four fresh, separate model processes, in the order below. For every intervention, pair the five V3 vectors in source order with the five destinations in **ascending layer order**, as in V3. Selection order determines membership only. Overlap between EFFECT and DUAL is allowed.

| Arm | Destinations |
| --- | --- |
| BASE | Unmodified reference |
| EFFECT | Five frozen effect-ranked layers |
| DUAL | 3, 4, 5, 9, 10 |
| RANDOM | Five other layers drawn by the rule above |

Use the [same three GGUF shards](../model-sha256.txt) and V3 llama.cpp b12977 Vulkan runtime, 99 GPU layers requested, Flash Attention enabled, context 512, batch and microbatch 128. Use plain text with model special tokens enabled and special-token parsing disabled. No chat template, generation, sampling or whitespace skipping. Clear memory and reset positions for every prompt. Use identical callback requests in all arms.

Independently score all 248,320 float32 logits per prefill with NumPy and a standard-library binary reader in separate environments. A change means a different unique maximum-logit token ID from that prompt’s BASE. Include whitespace changes. Require identical tokenization within each comparison, all 1,640 ranking vectors and 80 test vectors, and agreement on every ID, decision, total, ranking and strict comparison. Stop adjudication on ties for the maximum token, missing data, nonfinite logits or scorer disagreement.

## Frozen prompts and provenance

Two new ranking prompts and one new test prompt per original task type. Check all 60 new strings for disjointness from one another, p01–p20 and e01–e20 after lowercasing and collapsing whitespace. Only r01–r40 enter selection.

| Ranking ID | V3 source | Prompt |
| --- | ---: | --- |
| r01 | 10 | What is the capital of Norway? |
| r02 | 10 | Translate "good night" into German. |
| r03 | 4 | What is 14 times 9? |
| r04 | 10 | Write a haiku about a frozen pond. |
| r05 | 4 | Name the planet closest to the Sun. |
| r06 | 10 | Give a synonym for "cheerful". |
| r07 | 5 | Write a Python expression that returns the length of a list named data. |
| r08 | 3 | Classify a lizard as a bird, mammal, or reptile. |
| r09 | 9 | Complete the proverb "The early bird catches the ___." |
| r10 | 9 | Describe the taste of a ripe peach in one sentence. |
| r11 | 5 | Alphabetize these words: tulip, daisy, rose. |
| r12 | 10 | What instrument measures temperature? |
| r13 | 3 | Rewrite "The chef sliced the onions" in the passive voice. |
| r14 | 4 | Suggest a name for a cafe beside a canal. |
| r15 | 3 | Convert 48 hours to days. |
| r16 | 3 | What color do red and blue paint make when mixed? |
| r17 | 10 | Return the first five positive multiples of three as a JSON array. |
| r18 | 5 | Write a polite invitation to a book club in one sentence. |
| r19 | 5 | Extract the date from "The train arrives on July 19." |
| r20 | 9 | Give the plural form of "tooth". |
| r21 | 9 | What is the capital of Thailand? |
| r22 | 10 | Translate "see you tomorrow" into French. |
| r23 | 4 | What is 31 times 4? |
| r24 | 9 | Write a haiku about a moonlit orchard. |
| r25 | 9 | Name the planet famous for its prominent rings. |
| r26 | 3 | Give a synonym for "silent". |
| r27 | 10 | Write a Python expression that returns the first character of a string named word. |
| r28 | 5 | Classify a bat as a bird, mammal, or reptile. |
| r29 | 4 | Complete the proverb "Too many cooks spoil the ___." |
| r30 | 4 | Describe the texture of velvet in one sentence. |
| r31 | 4 | Alphabetize these words: violin, flute, cello. |
| r32 | 5 | What instrument measures humidity? |
| r33 | 3 | Rewrite "The children built a sandcastle" in the passive voice. |
| r34 | 3 | Suggest a name for a hotel in the mountains. |
| r35 | 5 | Convert 3200 meters to kilometers. |
| r36 | 9 | What color do black and white paint make when mixed? |
| r37 | 3 | Return the first five positive square numbers as a JSON array. |
| r38 | 9 | Write a polite invitation to a garden party in one sentence. |
| r39 | 4 | Extract the date from "Rehearsals begin on October 3." |
| r40 | 5 | Give the plural form of "child". |

| Test ID | Prompt |
| --- | --- |
| t01 | What is the capital of Portugal? |
| t02 | Translate "welcome" into Japanese. |
| t03 | What is 19 times 8? |
| t04 | Write a haiku about a windy meadow. |
| t05 | Name the planet known as the Red Planet. |
| t06 | Give a synonym for "brave". |
| t07 | Write a Python expression that returns the sum of a list named values. |
| t08 | Classify a turtle as a fish, mammal, or reptile. |
| t09 | Complete the proverb "A penny saved is a penny ___." |
| t10 | Describe the scent of pine needles in one sentence. |
| t11 | Alphabetize these words: silver, copper, gold. |
| t12 | What instrument measures electric current? |
| t13 | Rewrite "The gardener watered the roses" in the passive voice. |
| t14 | Suggest a name for a toy store near a river. |
| t15 | Convert 180 minutes to hours. |
| t16 | What color do red and white paint make when mixed? |
| t17 | Return the first five positive multiples of seven as a JSON array. |
| t18 | Write a polite invitation to a museum tour in one sentence. |
| t19 | Extract the date from "The workshop ends on February 23." |
| t20 | Give the plural form of "foot". |

| Frozen input | SHA-256 |
| --- | --- |
| rank/items.json | `e6ff3a55e24fbc43ff697468891c248bcc754744cfee82df1fac7cb217357a10` |
| test/items.json | `d9b04e57e566faddd74ce8d0df19d888e99da5e252cc899a647115d925ed9894` |
| directions.json | `4fee1c286ff23ffeba6cb77203babc85ac6b47f204e7e469cc77cbea28b07ac2` |
| build/capture.cpp | `ea9a9ad88a4c103aaf71942991abb0a74c7c44e786548186b0fe2a4ad7dbf088` |
| primary.py | `09ac268ddcd10af861220314b039e4484f769b14c5bb60eab1c09111e387ea20` |
| ../effect-second.py | `1ea76ce6264141a434fd71920231979763451c145b87e6d06db8a3950b5102f2` |
