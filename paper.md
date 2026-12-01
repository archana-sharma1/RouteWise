# Lightweight utility-aware routing across language-model agents
**Research draft — synthetic proof of concept; not submitted or peer reviewed**

## Abstract
We investigate inexpensive prompt-based selection among three model endpoints using sparse lexical features, classification, similarity retrieval and outcome prediction. A reproducible synthetic fixture enables verification of the offline evaluation pipeline. Experiments compare fixed-model and random baselines with learned policies and a hindsight oracle, including feature and objective ablations. The results demonstrate pipeline behavior only, not real-world model quality or savings.

## Introduction
Model selection must balance answer quality, inference resources and latency. We ask whether inexpensive routing can improve utility relative to fixed policies. Related approaches and benchmark resources are summarized in literature.md.

## Method
For prompt x and model m, estimate quality q using ridge regression on TF-IDF features. Select the model maximizing predicted quality minus weighted training-set average cost and latency. Compare logistic regression on utility-optimal labels and cosine-neighbor voting over mean utilities. The objective weights are specified in advance. Oracle selection uses observed held-out outcomes and is solely an upper bound.

## Experimental setup
480 simulated prompts from eight templates with 60 shared topic identifiers. Outcomes are independently sampled Bernoulli variables with template-specific probabilities. Grouped train/validation/test splits isolate topic identifiers, but templates are shared, so this is not evidence of out-of-domain generalization. Evaluate three split seeds and four cost weights; latency weight fixed at 0.02. Report quality, cost, latency, utility, regret and large-model share.

## Results
The following table is generated from actual execution of the synthetic experiment, averaged over three seeds at alpha=0.04 and beta=0.02. The units are illustrative.
| Router | Quality | Cost | Latency | Utility |
|---|---:|---:|---:|---:|
| small | 0.639 | 1.000 | 1.000 | 0.579 |
| medium | 0.792 | 3.000 | 2.000 | 0.632 |
| large | 0.919 | 9.000 | 5.000 | 0.459 |
| random | 0.808 | 4.478 | 2.739 | 0.574 |
| length | 0.639 | 1.000 | 1.000 | 0.579 |
| oracle | 0.919 | 2.328 | 1.664 | 0.793 |
| classifier | 0.692 | 1.750 | 1.375 | 0.594 |
| similarity | 0.808 | 3.250 | 2.125 | 0.636 |
| predictor | 0.825 | 3.333 | 2.167 | 0.648 |
| no_cost | 0.906 | 5.250 | 3.125 | 0.633 |
| no_latency | 0.844 | 3.833 | 2.417 | 0.643 |
| quality_only | 0.917 | 6.267 | 3.633 | 0.593 |
| unigram_only | 0.819 | 3.250 | 2.125 | 0.647 |

## Discussion and limitations
Differences reflect the fixture assumptions. Template overlap makes routing easier than in natural language. The oracle benefits from stochastic outcomes unavailable at inference. The current methods omit router runtime, uncertainty calibration and hardware-dependent cost. No live model inference or statistical significance testing has been completed. Do not infer publication-worthy empirical improvements.

## Next experiments
1. Collect real model outcomes, document environment and benchmark licenses.
2. Add multiple domains and hold out entire task families; remove duplicates.
3. Compare frozen transformer embeddings and a small PyTorch classifier against sparse methods.
4. Tune weights and thresholds on validation only; lock test set.
5. Measure router overhead, warm/cold latency, p95 latency and total compute; repeat across hardware.
6. Evaluate multiple latency weights and Pareto curves, calibrated uncertainty, escalation and agent cooperation.
7. Use paired bootstrap confidence intervals on held-out prompts, inspect failure categories, and publish per-prompt outcomes where permitted.

## Conclusion
The prototype provides a reproducible starting point for investigating routing. Real-data validation is necessary before any claims about quality, cost or latency can be supported.
