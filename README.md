# Do earnings-call transcripts predict post-earnings volatility beyond company identity?

DSAN 6600 (Deep Learning), Fall 2026, Matteo Balentine

An extension of Yu, Liu & He (2025), *Same Company, Same Signal* (ACL Findings), using the DEC dataset: 1,800 earnings calls from 90 S&P 500 companies, 2019–2023.

## The Question
Does what management and analysts said in an earnings call help predict how volatile the stock will be over the next three days, beyond what we already expect from that company's history? The target is the paper's volatility surprise: 3 day post call log volatility minus the company's past average, minus the calendar quarter average.

## The Findings, Summarized
No detectable call specific signal, and every model's skill comes mostly from company identity
- Call embeddings are almost purely a company fingerprint. A call's nearest neighbor in embedding space is another call from the same company 99.7% (MiniLM) and 95.9% (FinBERT) of the time
- Models trained on them learn raw volatility well, but mostly through recognizing the company. Removing each company's history from the embeddings removes that signal
- For the volatility surprise, no model beats predicting zero: single-vector, chunked, attention pooled, finance specific, identity removed, or tone based, across three test years (2021-2023)
- A detectability test shows that a call specific signal would need to explain about 10% of the variance (correlation roughly equal to .3) to be found. The conclusion is "no detectable signal at this scale:

![Calls cluster by company; removing company history dissolves the clusters](results/final_tsne_identity.png)

![Main comparison of all models on the surprise and on raw volatility](results/final_main_comparison.png)

## Story from Each Write up
| Stage | What it did | Write-up | Notebook | Video |
|---|---|---|---|---|
| **Check-in 1** | Problem framing, data cleaning, EDA, linear probe | [check-in-1.md](check-in-1.md) | [01_eda.ipynb](notebooks/01_eda.ipynb) | [video](https://drive.google.com/file/d/1LsKrESfZDzSLU8VF6uK9L_SBvAyjoIJX/view?usp=sharing) |
| **Check-in 2** | Neural baseline: MLP on the paper's single embedding per call (model A), identity ablations, positive control | [check-in-2.md](check-in-2.md) | [02_neural_baseline.ipynb](notebooks/02_neural_baseline.ipynb) | [video](https://drive.google.com/file/d/1QfGRn-6OetblQi3Bs6OCwqhlaY3ypqFJ/view?usp=sharing) |
| **Check-in 3** | Extension: ~150-word chunk embeddings with mean (B) or attention (C) pooling; shuffle test; segment and label ablations | [check-in-3.md](check-in-3.md) | [03_attention_extension.ipynb](notebooks/03_attention_extension.ipynb) | [video](https://drive.google.com/file/d/1RCyoWCltAN-Mr2aWJ82x_cP8CoVLrOYp/view?usp=sharing) |
| **Final** | FinBERT encoder (D, E), identity-removed embeddings (F), detectability test, walk-forward evaluation, attention diagnostics, tone features | **[final-report.md](final-report.md)** | [04_final_extensions.ipynb](notebooks/04_final_extensions.ipynb) | — |
| **Demo** | Rebuilds the key tables and figures from saved predictions in seconds | — | [05_final_figures.ipynb](notebooks/05_final_figures.ipynb) | — |

Start with [final-report.md](final-report.md) for the full technical walkthrough and narrative. This discusses the problem and motivation, data and evaluation, models, results, and failure analysis. It also touches on limitations and future work.

## Key Results
All comparisons are the gain in test MSE over the baseline models, with positive meaning a better model, with 95% company clustered bootstrap confidence intervals. The surprise volatility baseline model is predicting zero every time. The raw volatility baseline model is predicting the global mean every time.

| Model | Representation | Surprise (2023 test) | Raw volatility (2023 test) |
|---|---|---|---|
| A | Paper's single OpenAI vector (Check-in 2) | −0.0011 [−0.0067, 0.0041] | +0.021 [−0.007, 0.049] |
| B | MiniLM chunks, mean pooling | −0.0006 [−0.0073, 0.0059] | +0.055 [0.029, 0.088] |
| C | MiniLM chunks, attention pooling | −0.0011 [−0.0061, 0.0038] | +0.057 [0.030, 0.089] |
| D | FinBERT chunks, mean pooling | −0.0021 [−0.0060, 0.0017] | +0.039 [0.001, 0.078] |
| E | FinBERT chunks, attention pooling | −0.0002 [−0.0046, 0.0041] | +0.065 [0.035, 0.097] |
| F | FinBERT, company history removed (attention) | −0.0025 [−0.0084, 0.0035] | +0.010 [−0.023, 0.042] |

- Walk forward evaluation (2021-2023 pooled, 1080 test calls): no model beats predicting zero on the surprise. The largest upper bound is about .7% of predict zero MSE.
- Shuffle test: Swapping in another quarter's call from the same company leaves raw volatility predictions unchanged; swapping in a different company's call makes them worse than the global mean.

## Repository Layout
```
├── README.md                  ← you are here
├── final-report.md            ← full write-up
├── check-in-1.md, check-in-2.md, check-in-3.md
├── DATA.md                    ← how to obtain the data
├── requirements.txt
├── src/
│   └── pipeline.py            ← shared data loading, models, training, bootstrap
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_neural_baseline.ipynb
│   ├── 03_attention_extension.ipynb
│   ├── 04_final_extensions.ipynb
│   └── 05_final_figures.ipynb  ← quick demo
├── results/                   ← saved predictions, tables, and figures (ci2_*, ci3_*, final_*)
└── data/                      ← not tracked; see DATA.md
```

## Quick Demo
```
pip install -r requirements.txt
```

Then, open notebooks/05_final_figures.ipynb in VS Code or Jupyter


`05_final_figures.ipynb` uses the saved predictions in `results/` and the code in `src/`. It reproduces the main results tables and generates the main comparison and detectability figures. No transcripts, embeddings, or training are needed.

## Full Reproduction
**Environment:** `pip install -r requirements.txt`.

**Data:** The transcripts are academic use only and aren't redistributed here. Follow `DATA.md` to download them into `data/`

Run the notebooks in order. Each notebook saves what the next one needs

| Step | Notebook | Produces | Approx. time |
|---|---|---|---|
| 1 | `01_eda.ipynb` | Cleaned table `data/processed/dec_clean.csv` (target, splits) | minutes |
| 2 | `02_neural_baseline.ipynb` | Model A predictions → `results/ci2_test_preds*.csv` | minutes |
| 3 | `03_attention_extension.ipynb` | Q&A split, 150-word chunks, MiniLM embeddings (cached in `data/processed/`), models B/C | ~7 min embedding + training |
| 4 | `04_final_extensions.ipynb` | FinBERT embeddings and tone scores (cached), models D/E/F, detectability, walk-forward → `results/final_*` | ~50 min per FinBERT pass on first run; ~40 min training |
| 5 | `05_final_figures.ipynb` | Final tables and figures from `results/` | seconds |

Embeddings and tone scores are cached after the first run so reruns skip those steps. All models used fixed seeds.

## Attribution
Data and baseline from Yu et al. (2025), *Same Company, Same Signal* ([paper](https://aclanthology.org/2025.findings-acl.946/), [code/data](https://github.com/piqueyd/Same-Company-Same-Signal))

Encoders: *all-MiniLM-L6-v2 (sentence-transformers) and yiyanghkust/finbert-tone (Hugging Face)*.