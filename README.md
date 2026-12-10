# Evaluating Retrieval-Augmented Generation for Claim Verification

Master's thesis experiments — Heeraja Vechalapu, MSc in Artificial Intelligence and Data Science, Universidade de Évora, 2026.
Supervisor: João L. M. Pereira.
Presented at LEX26, July 2026.

## What this is

Climate claims spread fast and can sound convincing even when they are wrong, so they need to be checked against evidence. This project tests whether finding the right evidence first — with Retrieval-Augmented Generation (RAG) — actually leads to better verdicts.

It compares three pipelines on **1,381 claims from CLIMATE-FEVER**, using a fine-tuned **FLAN-T5-Base** model:

1. **LLM-only** — no retrieval
2. **Vanilla RAG** — BM25 retrieval over the dataset's evidence
3. **Enhanced RAG** — BM25 retrieval + cross-encoder re-ranking

## Main finding

Better retrieval does **not** automatically mean better verdicts.

- Enhanced RAG raised top-passage match from **35% to 49%**
- But accuracy barely changed: Vanilla RAG **54.9–55.2%**, Enhanced RAG **55.1–56.2%** across two training runs
- On SciFact (a second dataset), retrieval improved accuracy, but re-ranking did not

Results were checked with 5-fold cross-validation, significance tests, external baselines, and transfer to SciFact.

## Notebooks

| Notebook | What it does |
|---|---|
| `01_main_experiment.ipynb` | Main experiment: LLM-only vs Vanilla RAG vs Enhanced RAG |
| `02_main_experiment_crossvalidation.ipynb` | Main experiment with 5-fold cross-validation over all 1,381 claims |
| `03_zero_shot_baseline.ipynb` | Zero-shot baseline (BART-large-MNLI) on the same claims |
| `04_baseline_diggelmann_albert.ipynb` | External baseline: Diggelmann et al. with ALBERT, on FEVER as NLI |
| `05_baseline_diggelmann_full.ipynb` | External baseline: Diggelmann et al., full version on CLIMATE-FEVER |
| `06_baseline_climatebert.ipynb` | External baseline: ClimateBERT fact-checking |
| `07_scifact_crossdomain.ipynb` | Cross-domain transfer: CLIMATE-FEVER → SciFact |
| `08_separate_training_cv.ipynb` | Separate training + 5-fold retrieval ablation |
| `09_extra_checks_existing_data.ipynb` | Extra checks on existing data (13 Oct 2026, no training, no GPU — not part of the submitted thesis) |

## Tools

Python, PyTorch, Hugging Face Transformers, FLAN-T5, BERT, BM25 (`rank_bm25`), cross-encoder re-ranking, FAISS, scikit-learn, NumPy, pandas, Matplotlib.

See `requirements.txt` for the main packages.

## Data

- **CLIMATE-FEVER** — 1,381 claims (official JSONL release, read directly — the Hugging Face script loader no longer works with current `datasets` versions)
- **SciFact** — for cross-domain transfer
- **FEVER** — for the Diggelmann baselines

Datasets are downloaded from their public sources inside the notebooks; no dataset files are included in this repo.

## How to run

1. Create a Python environment and install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Open the notebooks in order, starting with `01_main_experiment.ipynb`.
3. Notebooks 01, 02 and 08 train models and need a GPU for reasonable run times. Notebook 09 needs no training and no GPU.

## Thesis

The full thesis is titled *Evaluating Retrieval-Augmented Generation for Claim Verification* (Universidade de Évora, 2026). The thesis text itself is not included in this repository — this repo contains the experiment code only.
