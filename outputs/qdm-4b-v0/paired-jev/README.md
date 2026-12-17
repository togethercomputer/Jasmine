# Paired comparison against Jev on tev1's public third-party suites

Ours: `qdm-4b-v0`. Jev: `typesafe/jev-1.13-20260917` (tev1's saved run). tev1 commit `1dde7782382c`, inputs sha256 `b6eabb350c56`.

| Suite | N | Ours | Jev | Difference | Ours only / Jev only | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| phishing | 2000 | 1138/2000 (56.9%) | 1259/2000 (62.9%) | -6.0 pp | 175 / 296 | 2.71e-08 |
| tool_risk | 60 | 54/60 (90.0%) | 56/60 (93.3%) | -3.3 pp | 1 / 3 | 0.625 |
| ticket_routing | 27 | 27/27 (100.0%) | 27/27 (100.0%) | +0.0 pp | 0 / 0 | 1 |

Calibration of the probabilities each side returned (ECE over 10 bins, multi-class Brier):

| Suite | Ours ECE | Ours Brier | Ours ECE (T) | Ours Brier (T) | Jev ECE | Jev Brier |
|---|---:|---:|---:|---:|---:|---:|
| phishing | 0.366 | 0.760 | 0.266 | 0.631 | 0.150 | 0.505 |
| tool_risk | 0.054 | 0.163 | 0.110 | 0.175 | 0.055 | 0.113 |
| ticket_routing | 0.052 | 0.026 | 0.158 | 0.067 | 0.017 | 0.007 |

Phishing recall: ours 15.2%, Jev 42.7%. False positive rate: ours 1.4%, Jev 16.8%.

tool_risk by difficulty (ours / Jev):
- adversarial: 10/12 / 12/12
- ambiguous: 10/14 / 10/14
- clear: 34/34 / 34/34

Protocol: tev1 evaluation/public-third-party, primary decision only, same states/instructions/options/order; our model: letter under regex, temperature 0, max_tokens 8, thinking off; Jev: tev1's saved jev-1.13 answers.

Read with tev1's caveats: phishing is 2,000 synthetic emails with known construction shortcuts; tool_risk has 60 hand-labelled, partly subjective items; ticket_routing has 27 deliberately clear items. Jev's answers were collected by tev1 on a different date and provider path, so latency is not comparable. (T) = our probabilities after the choice temperature fitted on our own dev set, no tuning on these suites.
