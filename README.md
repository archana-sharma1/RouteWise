# RouteWise: Cost-aware routing for multiple language models

An AI-assisted research prototype for selecting among three language-model agents using prompt features and predicted utility. This is independent portfolio work, not an official TU Dresden or Faerber Lab project. No claim of independent authorship or publication is made.

## Research question
Can inexpensive routing methods preserve answer quality while reducing inference cost and latency relative to always using a large model?

## Architecture
```mermaid
flowchart LR
 A[Prompt] --> B[TF-IDF features]
 B --> C[Classifier / similarity / performance predictor]
 C --> D{Select model}
 D --> E[Small agent]
 D --> F[Medium agent]
 D --> G[Large agent]
 E --> H[Response and metrics]
 F --> H
 G --> H
```
The agents are alternative model endpoints, not autonomous collaborating agents. The offline experiment selects one endpoint per prompt. The optional collector runs all endpoints to obtain counterfactual outcomes for evaluation.

## Quick start (Python 3.11 recommended)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
python -m pytest -q
python report.py
```
No API key or GPU required for the synthetic demonstration. `results/demo.csv` is generated from 480 synthetic prompts, not actual language-model responses. Cost and latency are artificial units. Do not interpret these results as real LLM performance.

## Real-model experiment (optional, not executed in the supplied environment)
```bash
pip install -r requirements-models.txt
python collect.py --limit 120 --out results/real.jsonl
python experiment.py --data results/real.jsonl --out results/real.csv
python report.py --input results/real.csv --out results/real.png
```
Uses Hugging Face Transformers, PyTorch, FLAN-T5 small/base/large and GSM8K. Network access and adequate RAM/disk are required. The collector records numerical-answer exact match, generation wall time and a parameter-token compute proxy (not money or measured FLOPs). It is a single-domain pilot; use broader benchmark data before drawing general conclusions. Record hardware, software versions, model revisions and dataset revision before publication. Latency excludes model loading and tokenization. For real data, normalize cost and latency against training-set reference scales and choose weights before interpreting the trade-offs; the current CLI uses raw supplied units. Do not compare simulated and real cost values directly.

## Evaluation protocol
Utility = quality − alpha × cost − beta × latency. Compare fixed small/medium/large, random, length heuristic, logistic classifier, cosine nearest-neighbor and ridge performance prediction. Oracle is a hindsight upper bound, not a deployable method. Grouped splits prevent topic IDs appearing in both train and test. Features and models are fitted only on training data; a validation partition is reserved for future tuning. Three seeds and four cost weights are evaluated; beta = 0.02. Ablations remove cost, latency, both, or bigram features. Report mean quality, cost, latency, utility, oracle regret and large-model share. No significance claim is made from three overlapping splits.

## Files
- `experiment.py`: offline routers, metrics and experiment grid
- `collect.py`: optional real model evaluation
- `report.py`: summary plot and table
- `tests/`: reproducibility and metric checks
- `research/`: literature review, paper draft, next experiments
- `results/`: generated synthetic results
- `.github/workflows/ci.yml`: automated smoke tests

## Responsible use
Review every function, rerun the experiments, and document your own modifications before presenting this as your work. The research-assistant application may require a pre-existing independently implemented project; this newly AI-assisted repository is not evidence that you already meet that requirement. Do not submit generated code as your own unaided work. No university affiliation or endorsement is implied.
