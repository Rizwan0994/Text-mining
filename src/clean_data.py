"""Step 2 - Cleaning, label assignment and train/validation/test split.

Every removal is counted and written to data/processed/cleaning_report.json
so the dashboard and the report can show exactly what happened.
"""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from src.collect_data import star_group
from src.config import (CLEAN_DATASET, CLEANING_REPORT, DATA_PROCESSED, LANGUAGES,
                        RANDOM_STATE, RAW_CHINESE, RAW_SPANISH)
from src.text_utils import fix_encoding, looks_english, prepare, script_ratio

MIN_TOKENS = {"es": 3, "zh": 3}
MIN_SCRIPT_RATIO = 0.5


def load_raw() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(RAW_SPANISH, encoding="utf-8"),
                    pd.read_csv(RAW_CHINESE, encoding="utf-8")], ignore_index=True)
    df["label"] = df["rating"].apply(lambda r: star_group(r) if pd.notna(r) else None)
    return df


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    report = {"raw_records": df["language"].value_counts().to_dict(),
              "missing_values_raw": {c: int(df[c].isna().sum()) for c in df.columns},
              "removed": {}}

    def drop(mask, reason):
        counts = df.loc[mask, "language"].value_counts().to_dict()
        report["removed"][reason] = {lang: int(counts.get(lang, 0)) for lang in LANGUAGES}
        return df.loc[~mask].copy()

    # 1. missing text or missing label
    df = drop(df["text"].isna() | (df["text"].astype(str).str.strip() == ""), "missing_text")
    df = drop(df["label"].isna(), "missing_or_unknown_label")

    # 2. encoding: count records whose text changes under encoding repair
    fixed = df["text"].apply(fix_encoding)
    changed = fixed != df["text"]
    report["encoding_repaired"] = {lang: int(changed[df["language"] == lang].sum()) for lang in LANGUAGES}

    # 3. clean + tokenise
    prepared = [prepare(t, lang) for t, lang in zip(df["text"], df["language"])]
    df["text_clean"] = [p[0] for p in prepared]
    df["tokens"] = [p[1] for p in prepared]
    df["n_chars"] = df["text_clean"].str.replace(" ", "", regex=False).str.len()
    df["n_tokens"] = df["tokens"].str.split().str.len().fillna(0).astype(int)

    # 4. irrelevant entries: wrong script/language, or too little content to judge
    ratio = [script_ratio(t, lang) for t, lang in zip(df["text_clean"], df["language"])]
    df = drop(pd.Series(ratio, index=df.index) < MIN_SCRIPT_RATIO, "wrong_script")
    english = [lang == "es" and looks_english(t) for t, lang in zip(df["text_clean"], df["language"])]
    df = drop(pd.Series(english, index=df.index), "english_text_in_spanish")
    too_short = df.apply(lambda r: r["n_tokens"] < MIN_TOKENS[r["language"]], axis=1)
    df = drop(too_short, "too_short")

    # 5. duplicates on the cleaned text; conflicting labels are removed entirely
    labels_per_text = df.groupby(["language", "text_clean"])["label"].transform("nunique")
    df = drop(labels_per_text > 1, "duplicate_conflicting_label")
    df = drop(df.duplicated(subset=["language", "text_clean"], keep="first"), "duplicate")

    # 6. stratified 70 / 15 / 15 split on language + label
    strata = df["language"] + "_" + df["label"]
    train_idx, rest_idx = train_test_split(df.index, test_size=0.30, stratify=strata,
                                           random_state=RANDOM_STATE)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.50, stratify=strata[rest_idx],
                                         random_state=RANDOM_STATE)
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "validation"
    df.loc[test_idx, "split"] = "test"

    cols = ["record_id", "language", "split", "label", "rating", "text", "text_clean",
            "tokens", "n_chars", "n_tokens", "restaurant_id", "review_date"]
    df = df[cols].sort_values("record_id").reset_index(drop=True)
    df.to_csv(CLEAN_DATASET, index=False, encoding="utf-8")

    report["clean_records"] = df["language"].value_counts().to_dict()
    report["class_counts"] = {lang: df[df["language"] == lang]["label"].value_counts().to_dict()
                              for lang in LANGUAGES}
    report["split_counts"] = pd.crosstab(df["split"], df["language"]).to_dict()
    report["settings"] = {"min_tokens": MIN_TOKENS, "min_script_ratio": MIN_SCRIPT_RATIO,
                          "split": "70/15/15 stratified on language+label",
                          "random_state": RANDOM_STATE}
    CLEANING_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
