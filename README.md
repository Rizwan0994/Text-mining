# Multilingual Sentiment Analysis and Analytical Dashboard

A Text Mining semester project. It classifies Spanish and Chinese (Mandarin) restaurant reviews
as Negative, Neutral or Positive, compares four classical models, and presents the results in an
offline desktop dashboard.

* **Spanish:** TripAdvisor reviews from Gijón, Spain (Zenodo, CC BY 4.0)
* **Chinese:** Dianping reviews from the ASAP dataset (GitHub, Apache 2.0)
* **Models:** Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest, all on
  TF-IDF features

Data sources, fields and labels are documented in [`data/README.md`](data/README.md). The full
report is in [`report/Report.pdf`](report/Report.pdf).

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the dashboard

The repository already contains the cleaned data, the trained models and the results, so the
dashboard works straight away and without an internet connection:

```bash
python -m app.main
```

| Page | Content |
|---|---|
| Dataset summary | Totals, records per language, removed records, classes per language, review explorer |
| Text analytics | Word frequencies, top TF-IDF terms, review length, cosine-similarity search |
| Sentiment | Classify your own Spanish or Chinese text with all four models; sentiment by language |
| Model evaluation | Comparison table, macro F1 charts, confusion matrices, misclassified reviews |
| Findings | Written interpretation of the results |

## Reproduce the results

```bash
python run_pipeline.py            # steps 1-5
python run_pipeline.py --from 2   # skip data collection and start from the saved raw data
```

| Step | Script | Output |
|---|---|---|
| 1 | `src/collect_data.py` | `data/raw/` (needs internet and `data/external/Gijón.zip` from Zenodo) |
| 2 | `src/clean_data.py` | `data/processed/` |
| 3 | `src/eda.py` | `outputs/figures/eda_*.png`, `outputs/metrics/eda_summary.json` |
| 4 | `src/train_models.py` | `models/`, `outputs/metrics/model_results.json` |
| 5 | `src/tfidf_similarity.py` | `outputs/metrics/tfidf_similarity.json` |

For step 1, download `Gijón.zip` from https://doi.org/10.5281/zenodo.14622324 into `data/external/`.
The random seed is fixed (42), so a new run gives the same files.

## Rebuild the report

1. Fill in the group and student details in `report/group_details.json`.
2. Run:

```bash
python -m report.capture_screenshots   # dashboard screenshots (optional)
python -m report.build_report          # writes report/Report.html
node report/make_pdf.js                # writes report/Report.pdf (needs Node.js and Playwright)
```

Instead of the last command, you can open `Report.html` in Chrome or Edge and use
**Print → Save as PDF** (A4, background graphics on).

## Test results (macro F1, test split)

| Model | Both | Spanish | Chinese |
|---|---:|---:|---:|
| Linear SVM | 0.749 | 0.798 | 0.698 |
| Logistic Regression (selected on validation) | 0.748 | 0.796 | 0.698 |
| Multinomial NB | 0.739 | 0.795 | 0.682 |
| Random Forest | 0.715 | 0.750 | 0.679 |

## Structure

```
app/            desktop dashboard (PySide6): main.py, pages.py, backend.py, findings.py, theme.py
src/            pipeline: config, text_utils, collect_data, clean_data, eda, train_models,
                tfidf_similarity, charts
data/raw/       sampled reviews as downloaded
data/processed/ cleaned dataset with labels and train/validation/test split
models/         TF-IDF vectorizer and the four trained models
outputs/        figures and metrics
report/         report builder, screenshots, Report.pdf
```

Fonts: Figtree and Noto Sans SC (SIL Open Font License). Icons: Lucide (ISC License).
