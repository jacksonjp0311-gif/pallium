# Edit test — Open

**2026-12-07 · Preregistration · Frozen before any edit or test prefill**

The [ranking run](../rankings.json) at `63459365882e4b8ab6843899caba72030f55bf7e` fixes the positions. Its two top quartiles intersect at zero-based layers **3, 4, 5, 9 and 10**. Only those five layers may be edited in the primary and ablation conditions. No pilot runs, post-outcome selection, retries or changes to the decision rule are allowed.

## Random control and isolation

The random control alone may use five other layers. Its isolated model instance is used exclusively for comparison and cannot affect the primary edit. Run the reference, agreement, ablation and random conditions in that order, each in a new process with a fresh model loaded from the original shards or a private copy. Never transfer edited state between processes. Each process exits before the next one starts.

Draw once without replacement from the 34 measured layers in 1–39 outside the agreement set. Use the SHA-256 of the LF-normalized `rankings.json` as a fixed seed, `c2ac17a9ecb9b115767c61ebc6bfcb0b73ea5aabbe703aae6681cbde25b4ea0c`. Sort the candidates by the ascending SHA-256 digest of the ASCII string `pallium-edit-v1/{seed}/{i}`, substituting the lowercase seed and unpadded decimal layer index. Take the first five, in draw order **21, 27, 20, 38, 34**. Use the same five for all prompts. No redraws.

## Conditions

Use a fresh private model state for each condition. Keep all original GGUF files read-only. Use the native attention output projection at each site, `attn_output.weight` for full attention and `ssm_out.weight` for linear attention. Each has 2,048 output rows of 4,096 Q8_0 coefficients.

| Condition | Prespecified operation |
| --- | --- |
| Reference | Run the unmodified model. |
| Agreement | At each of the five layers, cycle output rows 0 → 1 → 2 → 0. Move the entire packed rows with their scales. Leave every other row unchanged. |
| Ablation | Zero the same three output rows at the same five layers. Leave every other row unchanged. |
| Equal-count random positions | Apply the same three-row cycle only at layers **20, 21, 27, 34, 38** in the isolated comparison process. |

The fixed three-cycle is orthogonal with determinant +1. For a projection with singular value decomposition $W=U\Sigma V^\top$, left multiplication by the permutation $P$ gives $(PU)\Sigma V^\top$. This preserves the singular values and right factor. Verify the full packed row mapping and ensure that unselected coordinates stay unchanged. Reject any mismatch.

## Held-out prompts and readout

All 20 original prompts contributed to layer selection. The following fresh plain-text prompts match those task types in the original order. Freeze all 20 before use. The UTF-8 JSON array below, with two-space indentation and one final LF, has SHA-256 `e788597b5a88b48f97cd6d536ad6f110734e7e585d848684ceb329ff746bfe86`.

```json
[
  {
    "prompt_id": "e01",
    "prompt": "What is the capital of Peru?"
  },
  {
    "prompt_id": "e02",
    "prompt": "Translate \"thank you\" into Italian."
  },
  {
    "prompt_id": "e03",
    "prompt": "What is 23 times 7?"
  },
  {
    "prompt_id": "e04",
    "prompt": "Write a haiku about a misty harbor."
  },
  {
    "prompt_id": "e05",
    "prompt": "Name the smallest planet in our solar system."
  },
  {
    "prompt_id": "e06",
    "prompt": "Give a synonym for \"rapid\"."
  },
  {
    "prompt_id": "e07",
    "prompt": "Write a Python expression that returns the last item in a list named xs."
  },
  {
    "prompt_id": "e08",
    "prompt": "Classify a penguin as a bird, mammal, or reptile."
  },
  {
    "prompt_id": "e09",
    "prompt": "Complete the proverb \"Where there is smoke, there is ___.\""
  },
  {
    "prompt_id": "e10",
    "prompt": "Describe the sound of rain on a roof in one sentence."
  },
  {
    "prompt_id": "e11",
    "prompt": "Alphabetize these words: cedar, birch, maple."
  },
  {
    "prompt_id": "e12",
    "prompt": "What instrument measures wind speed?"
  },
  {
    "prompt_id": "e13",
    "prompt": "Rewrite \"The artist painted the mural\" in the passive voice."
  },
  {
    "prompt_id": "e14",
    "prompt": "Suggest a name for a bakery near a forest."
  },
  {
    "prompt_id": "e15",
    "prompt": "Convert 150 seconds to minutes."
  },
  {
    "prompt_id": "e16",
    "prompt": "What color do red and yellow paint make when mixed?"
  },
  {
    "prompt_id": "e17",
    "prompt": "Return the first five positive odd integers as a JSON array."
  },
  {
    "prompt_id": "e18",
    "prompt": "Write a polite invitation to a concert in one sentence."
  },
  {
    "prompt_id": "e19",
    "prompt": "Extract the date from \"The festival starts on April 12.\""
  },
  {
    "prompt_id": "e20",
    "prompt": "Give the plural form of \"goose\"."
  }
]
```

Use the [original Qwen4 shards](../model-sha256.txt) with llama.cpp b12977, Vulkan, 99 GPU layers requested, Flash Attention enabled, context 512 and batch and microbatch 128. Use a fresh prefill and cleared memory for each prompt in file order. Enable model special tokens, disable special-token parsing and use no chat template. Read the complete 248,320 native float32 logits at the final prompt token. Do not sample, generate, trim whitespace or skip tokens. Record raw vectors and hashes. Require all four conditions on all prompts.

## Success criterion and HOLD

For each prompt and condition, score one change if its unique maximum-logit token ID differs from the unmodified model's unique maximum. Score zero if the IDs agree. Compare raw counts over the same 20 prompts. The prediction is that the five top-ranked agreement nodes change the next token on **strictly more prompts than both** the same-position ablation and equal-count random positions. A tie with either control fails the criterion. This measures token change only.

Two separately implemented scorers must independently derive every token ID, change indicator, count and strict comparison from the saved logits. Neither scorer may read the other's decisions. Require complete agreement. A tied token maximum, missing vector, nonfinite value or scorer disagreement stops adjudication.

| Scorer | Frozen source SHA-256 |
| --- | --- |
| Primary, NumPy argmax and uniqueness check | `44ac39c6090eb3b940f071d9747c184be130a590206355fb129d1da6cfadd44d` |
| Independent Codex evaluator, separate process and maximum mask | `7d97ddad47a256d401ea94171b79d7bcfcac33a1253bcf933d495c1f4e476cf2` |

**Open. The HOLD remains until the preregistered criterion is met on held-out prompts.** The [Section 4 control](../PAPER.md#4-control-that-must-be-passed-before-the-hypothesis-is-considered-observed) separately requires correct-token and equal-budget value-space evidence. This edit test cannot establish that control.
