# Triadic Angular Ranking Test — Open

**2026-12-07 · Frozen before computing the angular matrix, ranking scores or new model outputs**

## Question and decision

On the same 20 fresh test prompts, does the triadic selection produce **strictly more non-punctuation next-token changes than each of the prior non-whitespace selection and a random selection**? Both independent scorers must confirm TRIADIC > NONWS and TRIADIC > RANDOM. A tie with either control fails. Report raw and non-whitespace changes separately. No reselection, substitutions, redraws, exclusions, metric changes or retries of evaluated conditions.

**Open. The HOLD remains until the preregistered criterion is met on held-out data.** This measures token changes. [Section 4](../PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed) separately requires correctness and an equal-budget value-space comparison.

## Eligible layers and directions

The angular score needs one recovered direction specific to each candidate layer. The [frozen search](../rankings.json) yielded accepted candidates at exactly **3, 4, 5, 9, 10, 11, 12 and 19**. This study ranks those eight layers only. Layer 0 had no incoming pair in that search. The other 31 layers had no accepted candidates. Their angular scores and products are undefined. Do not impute directions, expand tolerances or treat the prior prompt-based transfers as layer-specific recovery. All 40 layers remain possible destinations subject to the control rules below.

Use the highest-confidence accepted reconstructed input candidate per eligible layer, breaking ties by original prompt order then candidate index. Divide each by its Euclidean norm. Exact replay of the [V3 recovery](PRE_REG_EDIT_TEST_V3.md) against all 800 original hash-checked captures must reproduce every stored accepted confidence and angle under the [unchanged constraints](REVERSE_PROTOCOL.md). The five saved vectors must match byte for byte. Replay supplies the accepted winners at 11, 12 and 19. Use all 8,192 float64 coordinates. No new search, learning or weight changes.

## Three independent measurements

Run g01–g40 in order with a fresh unmodified BASE. Test one eligible layer per prefill with its own direction, in ascending layer order within each pass. Reset memory and positions before every prompt. Use separate prefills for the fixed-count pass A and the full magnitude sweep M, including two separate evaluations at 4×. BASE is shared within the ranking phase.

1. **Count.** In pass A count non-whitespace changes at 4× out of 40. Higher is better.
2. **First magnitude.** Run M1–M5 at local update-norm factors **1.25, 1.5, 2, 3, 4**, respectively. The onset is the smallest tested factor at which any of the 40 prompts has a non-whitespace change. Lower is better. Record all five counts. Do not interpolate or assume monotonicity. If no factor produces a change, record a null onset and a zero normalized magnitude score.
3. **Angle.** Independently of any outputs, compute the full 8 × 8 matrix of absolute cosines, |uᵢᵀuⱼ| / (‖uᵢ‖ ‖uⱼ‖), in float64. For each layer take the arithmetic mean of its seven off-diagonal entries. Lower is better. Preserve the full matrix and layer order.

Min-max scale each leg separately across eligible layers. For count use (x − min)/(max − min). For onset and mean absolute cosine use (max − x)/(max − min). Compute onset extrema among observed onsets only. A constant observed leg gives each observed entry 1, with missing onsets still 0. If every onset is missing, all magnitude scores are 0. Multiply the three scores without rounding. Sort by descending product, then lower zero-based layer index, including zero-product ties. Take exactly five.

**Commit the full ranking, matrix, top five and random draw before any test prefill**, including the test reference. Require that selection commit at test launch.

## Intervention and controls

At the final prompt position only, take the live incoming residual x and current native `l_last` output y. For d = y − x, unit direction u, a = uᵀd and factor f, write y′ = y + (sign(a)√(a² + (f² − 1)‖d‖²) − a)u. This is the prior rank-one update with target ‖y′ − x‖ = f‖d‖. Propagate earlier edits. Use float64 arithmetic and one float32 write with exact readback. Save x, y and y′. Require absolute norm-ratio error and off-direction change relative to ‖d‖ each at most 0.00001. Stop on missing sites, nonfinite values, zero norm or projection or failed checks.

Run z01–z20 in four separate fresh processes in this order. Apply **4×** at each edited site. Hold the five selected directions fixed across all interventions. Pair sources in ascending selected-layer order with ascending destinations, so TRIADIC uses each direction at its original layer. NONWS is a placement control using the prior five positions. Its directions can differ from the [previous test](PRE_REG_NONWS_RANKING.md). Overlap between TRIADIC and NONWS is allowed.

| Arm | Destinations |
| --- | --- |
| BASE | Unmodified reference |
| TRIADIC | Five selected by product |
| NONWS | 11, 15, 21, 22, 36 |
| RANDOM | Five other layers sampled without replacement |

Exclude the union of TRIADIC and NONWS from 0–39. Sort remaining indices by ascending SHA-256 of ASCII `pallium-triadic-v1/{seed}/{i}`, then lower index, and take the first five. Use unpadded decimal i and the LF-normalized rankings.json SHA-256 `c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c` as seed. Use the original Qwen4 [GGUF shards](../model-sha256.txt), llama.cpp b12977 Vulkan, 99 GPU layers requested, Flash Attention enabled, context 512, batch and microbatch 128. Use plain text in file order with model special tokens enabled and special-token parsing disabled. No template, sampling, generation or token skipping.

## Frozen readout

- **Raw** requires a different unique maximum-logit token ID from that prompt’s fresh BASE.
- **Non-whitespace** also requires that the new piece does not consist solely of ASCII space, LF and tab, including mixtures and repetitions, as in V2.
- **Non-punctuation** also excludes punctuation-only pieces. For this check only, ignore space, LF and tab around or between marks. Exclude any remaining single punctuation character, including equals, period, comma, colon, semicolon, hyphen, both quotes, parentheses, brackets and braces. To exclude punctuation-only repetitions and mixtures as well, reject every nonempty remainder composed entirely of ASCII `string.punctuation` or Unicode punctuation (category P). Thus a leading space followed by an equals sign fails. A word with punctuation qualifies if changed. Preserve original bytes and use UTF-8 with surrogate escape for classification.

Independently read all 248,320 float32 logits per prefill. One scorer uses NumPy and llama.cpp token-to-piece decoding without left stripping. The other reads NPY and the GGUF vocabulary directly with the Python standard library. Use separate environments without exchanging decisions. Require all 1,960 ranking and 80 test vectors, identical input tokenization within phase, and full agreement on IDs, piece bytes, classifications, change decisions, totals, onsets and strict comparisons. Stop adjudication on missing or nonfinite data, tied maxima, empty pieces or disagreement.

## Prompts and provenance

Two ranking prompts and one test prompt per original task type. Verify all 60 new texts are mutually distinct and disjoint from the 230 previous measurement, arithmetic, edit, ranking and test prompts after case folding and whitespace normalization.

| Rank ID | Prompt |
| --- | --- |
| g01 | What is the capital of Poland? |
| g02 | Translate "good evening" into Italian. |
| g03 | What is 24 times 7? |
| g04 | Write a haiku about a lighthouse in fog. |
| g05 | Which planet has a large storm called the Great Red Spot? |
| g06 | Give a synonym for "clever". |
| g07 | Write a Python expression that converts a string named city to uppercase. |
| g08 | Classify a crocodile as a fish, mammal, or reptile. |
| g09 | Complete the proverb "An apple a day keeps the doctor ___." |
| g10 | Describe the smell of wet earth in one sentence. |
| g11 | Alphabetize these words: cello, banjo, harp. |
| g12 | What instrument measures angles on a sheet of paper? |
| g13 | Rewrite "The mechanic repaired the engine" in the passive voice. |
| g14 | Suggest a name for a coffee shop near a railway station. |
| g15 | Convert 36 months to years. |
| g16 | What color do orange and white paint make when mixed? |
| g17 | Return the first five positive multiples of eleven as a JSON array. |
| g18 | Write a polite invitation to a dance recital in one sentence. |
| g19 | Extract the date from "The sale begins on May 14." |
| g20 | Give the plural form of "shelf". |
| g21 | What is the capital of Ghana? |
| g22 | Translate "please sit down" into German. |
| g23 | What is 15 times 12? |
| g24 | Write a haiku about a kite over a beach. |
| g25 | Which planet has two moons called Phobos and Deimos? |
| g26 | Give a synonym for "sleepy". |
| g27 | Write a Python expression that tests whether an integer named n is even. |
| g28 | Classify an otter as a mammal, fish, or bird. |
| g29 | Complete the proverb "Many hands make light ___." |
| g30 | Describe the sound of a crackling fire in one sentence. |
| g31 | Alphabetize these words: pepper, basil, thyme. |
| g32 | What instrument measures the speed of a car? |
| g33 | Rewrite "The baker decorated the cake" in the passive voice. |
| g34 | Suggest a name for a bicycle shop by a trail. |
| g35 | Convert 84 days to weeks. |
| g36 | What color do red and orange paint make when mixed? |
| g37 | Return the first five positive multiples of twelve as a JSON array. |
| g38 | Write a polite invitation to a science fair in one sentence. |
| g39 | Extract the date from "The tour departs on January 24." |
| g40 | Give the plural form of "calf". |

| Test ID | Prompt |
| --- | --- |
| z01 | What is the capital of Ireland? |
| z02 | Translate "see you later" into Portuguese. |
| z03 | What is 34 times 6? |
| z04 | Write a haiku about a robin in spring. |
| z05 | Which planet has a moon named Titan? |
| z06 | Give a synonym for "curious". |
| z07 | Write a Python expression that removes surrounding whitespace from a string named line. |
| z08 | Classify a hawk as a mammal, bird, or reptile. |
| z09 | Complete the proverb "Birds of a feather flock ___." |
| z10 | Describe the texture of a ripe pear in one sentence. |
| z11 | Alphabetize these words: denim, cotton, silk. |
| z12 | What instrument measures the distance traveled by a car? |
| z13 | Rewrite "The drummer played the solo" in the passive voice. |
| z14 | Suggest a name for a gallery beside a harbor. |
| z15 | Convert 8500 milliliters to liters. |
| z16 | What color do yellow and orange paint make when mixed? |
| z17 | Return the first five positive multiples of thirteen as a JSON array. |
| z18 | Write a polite invitation to a poetry reading in one sentence. |
| z19 | Extract the date from "The contest ends on December 11." |
| z20 | Give the plural form of "loaf". |

| Layer | Prompt | Candidate | Direction SHA-256 |
| ---: | --- | ---: | --- |
| 3 | p12 | 6 | `b434f11bafacc7db802fb98ff3832c3e2316bde59015ccdd2d0c69f8b639c320` |
| 4 | p12 | 6 | `771cb6e4f5f45682a5b86ea4c67375c74390f98e36b18ba9e0fc58d4506f4f42` |
| 5 | p06 | 30 | `bbfc5e67be3c58d90158a2fd0a8fd5dc0d196c70ea83f215f2fd145acaf47aa0` |
| 9 | p03 | 8 | `f0821f4abb29954d21f00a6d8dc57a7fbd70e85169eac0818b3d1b70f954c85b` |
| 10 | p16 | 10 | `5b66ae21350b9d44d9c778e37eaa87b0b85eeade50179bedfcd8c0b10a16e02b` |
| 11 | p10 | 18 | `219c9d7f436c2f57988b7984087ef1245d73c437b7930b4a5842d61b9d7584bf` |
| 12 | p18 | 4 | `b1e75a40db74cd13232b49cda87fe2732271779bbb393a353668a3b3b02d0205` |
| 19 | p05 | 17 | `c81253f7f148c70c91894697140513282145f3db73165d21e3ecdac782a16a09` |

| Frozen input | SHA-256 |
| --- | --- |
| rank/items.json | `c89a91c2279efea35409175e736cbbd0f08b29677e33c4e0a59b3a7f98b3ce24` |
| test/items.json | `a0841933de00040fba4759b5462f0d30930c30d8b836c7e023eaa1776f4ecc8a` |
| directions.json | `66b4547008addf62b800b12af55cdfe3c01df27de7c4a19ba740bcf61a69acdb` |
| build/capture.cpp | `90d5c67ab4eaaf86ad09f97d4eb91add1886bbae23d1237b1fad2c968eca3a16` |
| build/capture.exe | `4d5684e65f24ea53f3fa0870b2c1a47787cdd8917bff871644745d06e07058fd` |
| decoder/capture.cpp | `c60b212224be540292c566cc103bdbc124fb4ff84f277be1878c6b4a476ac549` |
| decoder/capture.exe | `8f7d01ccc284d1feaec27ee393cacfd0ef779baaaa29748ccc62b23487c793e6` |
| run.py | `339150e5ffded08d342022df8733e127c0e5cf6eef938b2d66da479fb43a80f3` |
| verify.py | `7996138641dfb5bc5cde3648dbe5c64cea65b841a6673cac7eb36121ada6c321` |
| primary.py | `6c39d9e12d6e764846952f8668ed4bd8c77069d884d247d91554211207756a55` |
| ../triadic-second.py | `512e366ad42d0a2c2543e8356f2cd4ede818c2577e3f6959d148624bbeb7b02c` |
| scores.py | `c04a4fd5c43bc21c911340ad2a1d6e6c3d48944edcf77208e3beace51a8ec433` |
| recover.py | `3a140b675d9bdb869c42d09a349807a4296f542ebc5478082a5869aa8fe33c38` |
