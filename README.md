# quality-decision-model

What it takes to train a Jev-style **quality decision model**: a model that takes a `state`
and a typed question and returns one option with a probability, no prose. This repo holds the
plan, the decision contract, and the small amount of code that is not already in
[togethercomputer/tev1](https://github.com/togethercomputer/tev1).

## Short answer

Together already has the first half. **Tev1-4B-experimental** is a $17 LoRA fine-tune of
Qwen3.5-4B on 37,840 classification-shaped examples that returns one option letter under a
regex constraint. It scores 88% on its own dev set and 100% on policy transfer, serves ~159
decisions/s per H100, and is priced at $0.042/M input, $0 output. Its recipe, builders, and
eval scripts are open.

What it is missing to be a *quality* decision model like Jev, in order of cost:

1. **The right data.** Tev1 was trained on NLI, BoolQ, Banking77, AG News, SST-5, and
   synthetic policy and routing trees. It has never seen a response-quality judgment, a
   faithfulness check, or a rubric score. On tev1's own paired rerun against Jev it tied on
   tool-risk and routing but got 50.6% vs Jev's 62.9% on phishing, with 1.3% recall. A
   quality model needs ~150k examples across pairwise preference, rubric scoring,
   faithfulness, criterion checks, policy, and tool-call quality, mostly human- or
   rule-labeled, trained at 8k rather than 2k tokens. This is the bulk of the work.
2. **Probabilities that mean something.** Jev's differentiator is calibration. An SFT
   model's logprobs are overconfident by construction. Per-kind temperature scaling fit on a
   dev split fixes most of it at zero training cost; soft labels from annotator disagreement
   fix more. RL ("RLCD") only pays off once there is an outcome signal that is not a
   per-example label. Do not run it before that.
3. **A fresh human-labeled test.** Tev1's numbers are reused development benchmarks.
   2–3k items, two annotators plus adjudication, scored once per release candidate.

Order-of-magnitude cost: low hundreds of dollars of training per run on a 4B, roughly twice
that on a 9B, $5–15k for the human test set, one ML engineer for five to six weeks plus a PM
at half time. Six weeks to a go/no-go. Details and gates in `docs/05-cost-and-timeline.md`.

## What is in this repo

| Path | What |
|---|---|
| `docs/01-decision-contract.md` | Jev's API shape, Tev1's, and this repo's: byte-compatible with Tev1 plus `kind`, probabilities, calibration |
| `docs/02-data-recipe.md` | Seven decision families, label sources, budgets, format rules, rights |
| `docs/03-training-and-calibration.md` | SFT → temperature scaling → soft labels → RL only with an outcome signal; what is out of scope |
| `docs/04-evaluation.md` | Dev / fresh test / paired Jev protocol; metrics; robustness checks |
| `docs/05-cost-and-timeline.md` | Compute, people, six-week plan, decisions the owner needs to make |
| `schemas/decision-record.schema.json` | Record schema (superset of tev1's) |
| `configs/sft-qwen3.5-{4b,9b}.json` | Training settings for tev1's `examples/train_together.py --settings` |
| `qdm/contract.py` | Validate records, render messages, build the Together request. Same `SYSTEM` string and payload as tev1 |
| `qdm/probs.py` | First-token logprobs over option letters → probability distribution; expected score |
| `qdm/calibration.py` | Temperature scaling, ECE, Brier, NLL, reliability table |
| `qdm/report.py` | `python -m qdm.report results.jsonl --calibrate dev.jsonl` |
| `examples/*.json` | A score, a noul, and a pairwise choice record for quality judging |
| `tests/` | 22 unit tests, standard library only |

Not in this repo on purpose: dataset builders, the training launcher, the endpoint evaluator.
Those live in tev1 and this contract is compatible with them. Extend there, consume here.

## Use

Python 3.12+, no dependencies.

```bash
python -m unittest discover -s tests -t . -v
```

Build a request for a deployed decision endpoint and read back a distribution:

```python
import json, os, urllib.request
from qdm import request_body, letter_distribution, apply_temperature

record = json.load(open("examples/faithfulness-noul.json"))
body = request_body(record, model=os.environ["TOGETHER_MODEL"])
req = urllib.request.Request("https://api.together.ai/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Authorization": f"Bearer {os.environ['TOGETHER_API_KEY']}",
                                      "Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req))
labels = [o["label"] for o in record["options"]]
dist = letter_distribution(resp["choices"][0]["logprobs"], labels)
probs = apply_temperature(dist["probs"], labels, temperature=1.0)  # replace with the fitted per-kind T
print(probs, dist["coverage"])
```

Score a results file (fields documented in `qdm/report.py`):

```bash
python -m qdm.report outputs/test/results.jsonl --calibrate outputs/dev/results.jsonl
```

## Sources

- Tev1 recipe, run record, and paired Jev rerun: https://github.com/togethercomputer/tev1
- Tev1 weights: https://huggingface.co/togethercomputer/Tev1-4B-experimental
- Together's write-up: https://www.together.ai/blog/how-to-train-your-own-jev
- Jev overviews (third-party; TypeSafe has not published architecture, weights, or a paper):
  https://www.datacamp.com/blog/system-one-models-jev ·
  https://www.firecrawl.dev/blog/what-is-jev ·
  https://www.analyticsvidhya.com/blog/2026/10/jev-vs-llm-as-a-judge-evals/ ·
  https://amplitude.com/blog/jev-analysis

## License

MIT for code and original documentation. Third-party datasets and model weights referenced
here keep their own terms.
