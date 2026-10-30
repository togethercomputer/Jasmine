# 2. Data recipe for a *quality* decision model

Tev1's mix is classification-shaped: NLI, BoolQ, Banking77, AG News, SST-5, synthetic policy
trees, priority routing, synthetic research taxonomy. That is why it is good at routing and
policy (100% on policy transfer, 93% on tool-risk) and poor out of domain (phishing recall
1.3% against Jev's 42.7% in tev1's own paired rerun). A quality decision model has to be
trained on quality decisions.

## Target decision families

Each family maps to a Jev question type and a concrete source of labels. Counts are a
starting budget, not a law; the mix is tuned on the dev set.

| Family | Kind | Label source | Budget |
|---|---|---|---:|
| Pairwise response preference (which answer is better) | choice (A / B / tie) | public preference sets with human labels; internal eval harness pairs | 40k |
| Rubric score of a single response (1–5) | score | public rubric-scored helpfulness/correctness sets; internal graded samples | 30k |
| Faithfulness / groundedness to a source | noul (+unknown) | summarization and RAG hallucination sets with span labels | 25k |
| Criterion checks ("follows the format", "answers the question", "safe to send") | noul | instruction-following sets with per-constraint verdicts; synthetic constraint checkers | 25k |
| Policy and rubric application (customer, moderation, routing) | choice / noul | reuse tev1 synthetic policy generator; add rubric trees with "not enough information" | 20k |
| Tool-call / agent-step quality (right tool, right args, safe) | choice / noul | function-calling eval traces with judged correctness | 15k |
| Adversarial: injection in state, option-order swaps, near-duplicate distractors | all | programmatic augmentation of the above | 10% of total |

Roughly 150k–175k training examples, 8–10k dev, and a separate fresh human-labeled test
(see doc 4). Tev1 reached 88% on its dev set with 38k; quality judgments are harder and
longer, so expect to need the larger budget and to iterate the mix twice.

## Why these and not "LLM-judge labels"

Distilling a frontier LLM judge into the decision model is the fast path and the wrong
default: it caps quality at the judge's error rate, inherits its biases (length, position,
self-preference), and makes the probability head learn the judge's overconfidence. Use
human labels where they exist, executable rules where they can be written (tev1's policy
trees are the model for this), and LLM labels only as a third tier that is tagged in
`provenance` so it can be ablated and down-weighted.

## Format rules (inherited from tev1, plus two)

- `state`, `question`, `options` with consecutive labels A–X, unique keys, descriptions.
- Render with the base model's tokenizer and non-thinking chat template; completion is the
  letter plus EOS; loss on completions only.
- Every variant of one underlying document or case shares a `group_id` and stays in one split.
- New: long states. Quality judging needs the full transcript or source; train at 8k tokens
  (configs/) and sample some states up to 16k. Tev1 trained at 2,048 and its longest sequence
  was 1,526 tokens.
- New: `soft_labels` when annotators disagree. Keep the hard `answer` as the majority, store
  the distribution, and use it for label smoothing in stage 2b and as a calibration target.

## Sources and rights

Lock every public source by repository and revision (`sources.lock.json` pattern from tev1)
and record license metadata per source before any combined dataset leaves the machine. Tev1
flagged AG News and SST-5 as needing review before redistribution; apply the same review to
preference datasets, several of which have research-only or share-alike terms. Internal
data (eval harness outputs, customer traces) needs an explicit rights decision per source.
Default is that the recipe is publishable and the data stays local.

## Build pipeline

Extend tev1's builders rather than replacing them: `fetch_sources.py` → one builder per
family → `validate_*.py` → a final merge that deduplicates on normalized state, checks split
isolation and template alignment, and writes `manifest.json`, `membership.json`,
`validation.json`. The output `instruction/train.jsonl` and `dev.jsonl` feed
`examples/train_together.py --data ... --settings configs/sft-qwen3.5-4b.json` directly.
