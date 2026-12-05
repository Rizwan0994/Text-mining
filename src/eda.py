"""Step 3 - Exploratory data analysis.

Writes outputs/metrics/eda_summary.json and the EDA figures in outputs/figures.
"""
import json
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from src import charts
from src.config import CLEAN_DATASET, CLEANING_REPORT, FIGURES, LABELS, LANGUAGES, METRICS

NEGATIONS = {"es": {"no", "ni", "nunca", "jamas", "sin", "tampoco", "nada", "nadie",
                    "ningun", "ninguno", "ninguna"},
             "zh": {"不", "没", "没有", "别", "无", "未", "非", "不是", "不会", "不能", "不要"}}


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DATASET, encoding="utf-8")
    df["tokens"] = df["tokens"].fillna("")
    return df


def word_counts(series: pd.Series) -> Counter:
    counter = Counter()
    for tokens in series:
        counter.update(tokens.split())
    return counter


def summarise(df: pd.DataFrame, cleaning: dict) -> dict:
    out = {"records": int(len(df)), "languages": {}}
    for lang in LANGUAGES:
        sub = df[df["language"] == lang]
        if sub.empty:
            continue
        has_neg = sub["tokens"].apply(lambda t: bool(NEGATIONS[lang] & set(t.split())))
        out["languages"][lang] = {
            "records": int(len(sub)),
            "raw_records": int(cleaning["raw_records"].get(lang, 0)),
            "removed": int(sum(v.get(lang, 0) for v in cleaning["removed"].values())),
            "class_counts": {lab: int((sub["label"] == lab).sum()) for lab in LABELS},
            "rating_counts": {str(k): int(v) for k, v in sub["rating"].value_counts().sort_index().items()},
            "chars": sub["n_chars"].describe().round(1).to_dict(),
            "tokens": sub["n_tokens"].describe().round(1).to_dict(),
            "median_tokens_by_label": {lab: float(sub.loc[sub["label"] == lab, "n_tokens"].median())
                                       for lab in LABELS},
            "vocabulary_size": len(word_counts(sub["tokens"])),
            "top_words": word_counts(sub["tokens"]).most_common(30),
            "top_words_by_label": {lab: word_counts(sub.loc[sub["label"] == lab, "tokens"]).most_common(15)
                                   for lab in LABELS},
            "negation_share_by_label": {lab: round(float(has_neg[sub["label"] == lab].mean()), 4)
                                        for lab in LABELS},
        }
    return out


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_figures(df: pd.DataFrame, summary: dict):
    charts.setup_fonts()
    langs = [lang for lang in LANGUAGES if lang in summary["languages"]]

    fig, ax = plt.subplots(figsize=(7, 2.6))
    charts.hbars(ax, [LANGUAGES[lang] for lang in langs],
                 [summary["languages"][lang]["records"] for lang in langs],
                 title="Records per language after cleaning")
    save(fig, "eda_records_per_language.png")

    fig, ax = plt.subplots(figsize=(7, 2.8))
    charts.sentiment_share(ax, {lang: summary["languages"][lang]["class_counts"] for lang in langs},
                           title="Sentiment classes per language")
    save(fig, "eda_sentiment_by_language.png")

    medians = {lang: summary["languages"][lang]["tokens"]["50%"] for lang in langs}
    longer = max(medians, key=medians.get)
    ratio = medians[longer] / max(min(medians.values()), 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    charts.length_box(axes[0], {lang: df.loc[df["language"] == lang, "n_tokens"] for lang in langs},
                      title=f"{LANGUAGES[longer].split(' ')[0]} reviews are {ratio:.1f}x longer (median)")
    charts.grouped_by_label(axes[1], {lang: summary["languages"][lang]["median_tokens_by_label"]
                                      for lang in langs}, title="Median length by sentiment")
    fig.tight_layout()
    save(fig, "eda_text_length.png")

    for lang in langs:
        top = summary["languages"][lang]["top_words"][:20]
        fig, ax = plt.subplots(figsize=(6, 5.6))
        charts.hbars(ax, [w for w, _ in top], [c for _, c in top], color=charts.LANGUAGE_COLORS[lang],
                     title=f"Most frequent words: {LANGUAGES[lang]}", xlabel="Occurrences")
        save(fig, f"eda_top_words_{lang}.png")

    fig, ax = plt.subplots(figsize=(7, 3))
    charts.grouped_by_label(ax, {lang: {lab: v * 100 for lab, v in
                                        summary["languages"][lang]["negation_share_by_label"].items()}
                                 for lang in langs},
                            title="Share of reviews containing a negation word", ylabel="% of reviews")
    save(fig, "eda_negation_share.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    cleaning = json.loads(CLEANING_REPORT.read_text(encoding="utf-8"))
    summary = summarise(df, cleaning)
    (METRICS / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    make_figures(df, summary)
    for lang, info in summary["languages"].items():
        print(f"{LANGUAGES[lang]}: {info['records']} records, median {info['tokens']['50%']} tokens, "
              f"vocabulary {info['vocabulary_size']}")


if __name__ == "__main__":
    main()
