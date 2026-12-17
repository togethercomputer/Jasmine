# 5. What it costs and how long it takes

Numbers are planning estimates. Tev1's blog figure for its training run was about $17;
everything below scales from that and from its measured serving profile.

## Compute

| Item | Estimate | Basis |
|---|---|---|
| Stage 1 SFT, Qwen3.5-4B LoRA, ~160k examples at ~1.5k mean tokens, 2 epochs | low hundreds of dollars per run | ~480M training tokens vs. tev1's ~17M for ~$17; 3–4 runs to tune the mix |
| Stage 1 on 9B | about 2x the 4B | same data |
| Stage 2 temperature fit | negligible | one dev pass through the endpoint |
| Stage 3 RL (only with an outcome signal) | ~$1–5k | GRPO on the RL service, 4B, short rollouts (one token), cost is dominated by prefill of long states |
| Evaluation passes against our endpoint | tens of dollars | 10k decisions at ~200 input tokens is ~2M tokens |
| Jev paired comparison | single-digit dollars | tev1's full third-party rerun cost $0.047 on Jev |
| Dedicated endpoint during development | 1x H100 hourly rate × hours up | one output token per decision; measure throughput on your own endpoint |

## People and labels

| Item | Estimate |
|---|---|
| Fresh human-labeled test, 2–3k items, two annotators + adjudication | $5–15k vendor, or 2–3 SME-weeks internal |
| Spot audit of public labels, 200 per family | 1 SME-week |
| One ML engineer (data builders, training, eval harness) | 5–6 weeks |
| One PM / eval owner (decision taxonomy, annotation guide, rights review, launch) | ~50% for 6 weeks |

## Timeline (six weeks to a v1 decision)

| Week | Output | Gate |
|---|---|---|
| 1 | Decision taxonomy agreed; annotation guide; source lock with licenses; fresh-test sampling frame frozen | taxonomy signed off |
| 2 | Builders for the first four families; validation passing; dev split; annotation started | `build_all` reproducible |
| 3 | Stage 1 run v0 on 4B; dev report; mix adjustments | valid rate 100%, dev accuracy trend |
| 4 | Stage 1 v1 (+9B if needed); temperature fit; robustness checks | ECE < 0.05 per kind |
| 5 | Fresh test scored once; paired Jev comparison; cost per 1k decisions | numbers for the write-up |
| 6 | Serving config (hard cap, regex, prefix-cache-friendly layout); run record; go/no-go | decision |

Stage 3 is not in the six weeks. It starts only when a production outcome signal exists.

## Decisions needed from the owner before week 1

1. Which quality decisions matter first (the seven families in doc 2 are a proposal).
2. Is a calibrated probability a product requirement, or is argmax enough for v1? It changes
   the annotation guide (soft labels) and the eval budget.
3. Which internal data may be used, and may the resulting dataset be published or only the recipe.
4. 4B-first with a 9B fallback, or 9B from the start.
