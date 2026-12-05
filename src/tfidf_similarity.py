"""Step 5 - TF-IDF term analysis and cosine similarity.

Uses the vectorizer saved by train_models.py (fitted on training data only).
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src import charts
from src.config import CLEAN_DATASET, FIGURES, LABELS, LANGUAGES, METRICS, RANDOM_STATE, VECTORIZER_FILE


def top_terms(matrix, terms, n=20):
    mean = np.asarray(matrix.mean(axis=0)).ravel()
    order = mean.argsort()[::-1][:n]
    return [(terms[i], round(float(mean[i]), 5)) for i in order]


def nearest(X_query, X_pool, pool: pd.DataFrame, k=5):
    sims = cosine_similarity(X_query, X_pool).ravel()
    order = sims.argsort()[::-1][:k]
    return [{"record_id": pool.iloc[i]["record_id"], "label": pool.iloc[i]["label"],
             "similarity": round(float(sims[i]), 4), "text": pool.iloc[i]["text"][:300]} for i in order]


def main():
    vectorizer = joblib.load(VECTORIZER_FILE)
    terms = vectorizer.get_feature_names_out()
    df = pd.read_csv(CLEAN_DATASET, encoding="utf-8")
    df["tokens"] = df["tokens"].fillna("")
    X = vectorizer.transform(df["tokens"])
    train_mask = (df["split"] == "train").to_numpy()
    result = {"top_terms": {}, "top_terms_by_label": {}, "examples": {}, "neighbour_agreement": {}}

    for lang in LANGUAGES:
        lang_mask = (df["language"] == lang).to_numpy()
        result["top_terms"][lang] = top_terms(X[train_mask & lang_mask], terms)
        result["top_terms_by_label"][lang] = {
            lab: top_terms(X[train_mask & lang_mask & (df["label"] == lab).to_numpy()], terms, 12)
            for lab in LABELS}

        # Example: one test review per class and its five most similar training reviews.
        pool_mask = train_mask & lang_mask
        pool = df[pool_mask].reset_index(drop=True)
        X_pool = X[pool_mask]
        test = df[(df["split"] == "test") & (df["language"] == lang)]
        examples = []
        for lab in LABELS:
            cand = test[(test["label"] == lab) & test["n_tokens"].between(12, 40)]
            if cand.empty:
                cand = test[test["label"] == lab]
            row = cand.sample(1, random_state=RANDOM_STATE).iloc[0]
            examples.append({"query": {"record_id": row["record_id"], "label": lab, "text": row["text"][:300]},
                             "neighbours": nearest(X[df.index.get_loc(row.name)], X_pool, pool)})
        result["examples"][lang] = examples

        # How often does the most similar training review share the label?
        X_test = X[(df["split"] == "test").to_numpy() & lang_mask]
        sims = cosine_similarity(X_test, X_pool)
        top1 = pool["label"].to_numpy()[sims.argmax(axis=1)]
        result["neighbour_agreement"][lang] = round(float((top1 == test["label"].to_numpy()).mean()), 4)
        result.setdefault("mean_top1_similarity", {})[lang] = round(float(sims.max(axis=1).mean()), 4)

    # Cross-language similarity: the two vocabularies do not overlap.
    rng = np.random.default_rng(RANDOM_STATE)
    es_idx = rng.choice(np.flatnonzero(df["language"] == "es"), 300, replace=False)
    zh_idx = rng.choice(np.flatnonzero(df["language"] == "zh"), 300, replace=False)
    result["cross_language_mean_similarity"] = round(float(cosine_similarity(X[es_idx], X[zh_idx]).mean()), 6)
    vocab_lang = pd.Series(terms).str.contains(r"[一-鿿]")
    result["vocabulary_by_language"] = {"zh": int(vocab_lang.sum()), "es": int((~vocab_lang).sum())}

    (METRICS / "tfidf_similarity.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")

    charts.setup_fonts()
    for lang in LANGUAGES:
        top = result["top_terms"][lang][:20]
        fig, ax = plt.subplots(figsize=(6, 5.6))
        charts.hbars(ax, [t for t, _ in top], [s for _, s in top], color=charts.LANGUAGE_COLORS[lang],
                     fmt="{:.4f}", title=f"Top TF-IDF terms: {LANGUAGES[lang]}", xlabel="Mean TF-IDF weight")
        fig.savefig(FIGURES / f"tfidf_top_terms_{lang}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    for lang in LANGUAGES:
        print(f"{LANGUAGES[lang]}: top-1 neighbour shares label {result['neighbour_agreement'][lang]:.1%}")
    print(f"Mean Spanish-Chinese cosine similarity: {result['cross_language_mean_similarity']}")


if __name__ == "__main__":
    main()
