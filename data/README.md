# Data documentation

## Sources

| | Spanish (`es`) | Chinese, Mandarin (`zh`) |
|---|---|---|
| Dataset | TripAdvisor Restaurant Reviews v2.0.0, Gijón (Spain) city file | ASAP: Aspect category Sentiment Analysis and rating Prediction |
| Authors | Pérez-Núñez, Blanco, Bolón-Canedo & Remeseiro (2025) | Bu et al. (NAACL 2021), Meituan-Dianping |
| Original website | TripAdvisor | Dianping (Meituan's review app) |
| Download | https://doi.org/10.5281/zenodo.14622324, file `Gijón.zip` | https://github.com/Meituan-Dianping/asap (`data/train.csv`, `dev.csv`, `test.csv`) |
| Licence | CC BY 4.0 | Apache 2.0 |
| Records in release | 82,142 reviews in all languages, 78,790 in Spanish | 46,730 |
| Review dates | 2008-01-01 to 2023-09-05 | not published |

**Collection date:** 2026-12-05 (UTC); the exact time is in `raw/collection_log.json`.

**Collection method:** `src/collect_data.py` downloads the three ASAP CSV files over HTTPS and reads
`Gijón.zip` (downloaded manually from Zenodo into `data/external/`; MD5
`1f43c25c039625073eb4139c4e455def`). URLs, sizes and SHA-256 checksums are logged in
`raw/collection_log.json`.

**Website terms and privacy:** the TripAdvisor and Dianping terms forbid automated scraping, so no
website was scraped. Only the published research releases are used, under their open licences.
TripAdvisor user ids and image links are not kept, and `users.pkl` in the Zenodo archive is never
opened. ASAP contains no user information.

## Sampling

Both platforms are mostly positive (71% of the Spanish and 79% of the Chinese reviews have 4-5
stars). We drew at most 3,400 reviews per sentiment group and language at random (`random_state=42`).
From the Gijón file we used only reviews tagged `es`; 3,352 reviews in other languages were excluded.

## Files

| File | Records | Content |
|---|---|---|
| `raw/spanish_raw.csv` | 10,200 | Sampled Spanish reviews, original text |
| `raw/chinese_raw.csv` | 9,932 | Sampled Chinese reviews, original text |
| `raw/collection_log.json` | | Sources, date, checksums, full-release star counts |
| `processed/clean_dataset.csv` | 20,122 | Cleaned text, tokens, label and split |
| `processed/cleaning_report.json` | | Missing values, removed records by reason, class and split counts |

## Fields

| Field | Description |
|---|---|
| `record_id` | Our id, `es-00000` or `zh-00000` |
| `language` | `es` (Spanish) or `zh` (Chinese) |
| `text` | Original review text. Spanish: title + text, with the title dropped when it repeats the start of the text (221 cases) |
| `rating` | Star rating 1-5 (TripAdvisor stores 10-50; we divide by 10) |
| `source_review_id` | Review id in the original release |
| `restaurant_id` | TripAdvisor restaurant id (Spanish only) |
| `review_date` | Review date (Spanish only) |
| `source_file`, `source_url` | Release file; TripAdvisor review page (Spanish) or repository URL (Chinese) |
| `label` | Negative / Neutral / Positive (processed only) |
| `split` | train / validation / test, 70/15/15, stratified by language and label (processed only) |
| `text_clean`, `tokens`, `n_chars`, `n_tokens` | Cleaned text, space-separated tokens and lengths (processed only) |

## Labels

The label comes from the reviewer's star rating, with the same rule for both languages:

* 1-2 stars: **Negative** (dissatisfied)
* 3 stars: **Neutral** (mixed or average experience)
* 4-5 stars: **Positive** (satisfied)

## Missing values

No record is missing its text or rating. `restaurant_id` and `review_date` are empty for all
Chinese records because ASAP does not publish them. ASAP's 18 aspect-level labels are not used.

## Class distribution after cleaning

| Class | Spanish | Chinese | Total |
|---|---:|---:|---:|
| Negative | 3,399 | 3,130 | 6,529 |
| Neutral | 3,399 | 3,398 | 6,797 |
| Positive | 3,400 | 3,396 | 6,796 |
| **Total** | **10,198** | **9,924** | **20,122** |

The Chinese Negative class is smaller because the whole ASAP release has only 3,132 reviews with
1-2 stars. Cleaning removed 2 Spanish and 8 Chinese records (wrong script, too short, duplicates).
See `processed/cleaning_report.json`.
