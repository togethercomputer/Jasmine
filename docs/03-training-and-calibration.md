# 3. Training and calibration

Three stages. Each has an exit metric; do not start the next until the previous one clears it.

## Stage 1: SFT baseline (reuse tev1)

LoRA SFT on Qwen3.5-4B with the data from doc 2, run with `train/train_lora.py` on your
own GPUs or `train/train_together.py` as a Together job, both reading
`configs/sft-qwen3.5-4b.json`. Changes from tev1's new-v1
recipe and why:

| Setting | tev1 | here | reason |
|---|---|---|---|
| max_seq_length | 2,048 | 8,192 | transcripts and sources |
| LoRA rank / alpha | 8 / 16 | 16 / 32 | harder, more heterogeneous mix |
| epochs | 1 | 2 | 1 epoch under-fit on the harder families in early sweeps elsewhere; verify on dev |
| suffix | tev1-4B-experimental | qdm-4b-v0 | |

Everything else stays: completion-only loss, cosine schedule, warmup 0.03, packing, seed 42.
If 4B plateaus on long-state families, `configs/sft-qwen3.5-9b.json` is the same recipe on
the 9B; expect about twice the training and serving cost.

Exit: dev accuracy per family within 5 points of the human inter-annotator agreement for that
family, valid-letter rate 100%, permutation consistency above 95%.

## Stage 2: calibration

2a. **Post-hoc temperature scaling.** Extract letter distributions on the dev split
(`qdm.probs`), fit one temperature per kind (`qdm.calibration.fit_temperature`), and ship the
temperatures alongside the endpoint. This is a one-scalar fit with no retraining, and it is
what makes the logprob a usable probability. Exit: ECE below 0.05 per kind on dev, Brier
improves over raw.

2b. **Calibration-aware fine-tune (only if 2a is not enough).** Hard one-hot targets push
the model to overconfidence. Replace them with `soft_labels` where annotators disagreed and
apply light label smoothing elsewhere, then re-run stage 1. This usually buys a few ECE points
at zero architectural cost. It also means the completion-only cross-entropy loss is already a
proper scoring rule over the letter distribution, which matters for how to read stage 3.

## Stage 3: RL for calibrated decisions, if and only if there is an outcome signal

TypeSafe's RLCD is the headline. Be precise about what it buys with a single-token output:

- Cross-entropy on the gold letter *is* a proper scoring rule. For labeled examples, RL with a
  Brier or log-score reward on the letter distribution optimizes the same thing SFT already
  does, more expensively and with more variance. Do not run it for that.
- RL earns its cost when the reward is **not** a per-example label: downstream outcomes
  (the ticket was actually resolved by the chosen team, the "safe to send" decision did not
  bounce, the preferred response won in production), consistency rewards across permutations
  and paraphrases, or abstention rewards that trade accuracy for coverage. Those are
  non-differentiable and arrive later than the decision.

Recipe when that signal exists: GRPO on Together's RL fine-tuning service, sampling the
single letter at temperature 1 from the SFT checkpoint, reward = outcome-based proper score
minus a KL penalty to the SFT policy, with a permutation-consistency term. Keep the letter
format and the regex constraint; never reward free text. Exit: Brier on outcome-labeled
holdout improves over stage 2 without accuracy loss on the human-labeled test.

## What is explicitly out of scope for v1

A non-autoregressive parallel sampler like TypeSafe describes. It is a model-architecture
research project. The autoregressive single-letter design with prefix caching gets the same
API shape at Tev1's measured ~159 decisions/s per H100; revisit only if latency or cost per
decision becomes the blocker after v1 ships.

## Reproducibility

Every run writes a `runs/<name>/` record in tev1's shape: job id, exact settings, dataset
manifest hash, evaluation report, and limits of what was verified. Tev1 lost its own job's
settings to an API 403 during cleanup and had to label its recipe as "proposed"; record them
at launch time.
