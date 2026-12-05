"""Step 4 - TF-IDF features and the four sentiment models.

* The TF-IDF vectorizer is fitted on the training split only (no leakage).
* Hyper-parameters are chosen on the validation split by macro F1.
* The test split is used once, at the end, for the reported results.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import (CLEAN_DATASET, LABELS, LANGUAGES, METRICS, MODEL_FILES, MODELS_DIR,
                        RANDOM_STATE, VECTORIZER_FILE)

TFIDF_PARAMS = dict(token_pattern=r"(?u)\S+", lowercase=False, ngram_range=(1, 2), min_df=2,
                    max_df=0.9, sublinear_tf=True, max_features=60000)

# Candidate settings for each model, compared on the validation split.
CANDIDATES = {
    "Multinomial NB": [
        {"alpha": a} for a in (0.3, 1.0, 2.0, 4.0, 8.0)
    ],
    "Logistic Regression": [
        {"C": c, "class_weight": "balanced", "max_iter": 3000} for c in (0.25, 0.5, 1.0, 4.0)
    ],
    "Linear SVM": [
        {"C": c, "class_weight": "balanced"} for c in (0.03, 0.05, 0.1, 0.3)
    ],
    "Random Forest": [
        {"n_estimators": 300, "min_samples_leaf": leaf, "max_features": "sqrt",
         "class_weight": "balanced_subsample", "n_jobs": -1, "random_state": RANDOM_STATE}
        for leaf in (1, 3, 5)
    ],
}
BUILDERS = {
    "Multinomial NB": MultinomialNB,
    "Logistic Regression": LogisticRegression,
    "Linear SVM": LinearSVC,
    "Random Forest": RandomForestClassifier,
}


def evaluate(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro",
                                                 zero_division=0)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
        "f1_macro": round(f, 4),
        "f1_weighted": round(f1_score(y_true, y_pred, labels=LABELS, average="weighted"), 4),
        "per_class": {k: {m: round(v, 4) for m, v in vals.items()}
                      for k, vals in classification_report(y_true, y_pred, labels=LABELS,
                                                           output_dict=True, zero_division=0).items()
                      if k in LABELS},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "support": int(len(y_true)),
    }


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_DATASET, encoding="utf-8")
    df["tokens"] = df["tokens"].fillna("")
    train, val, test = (df[df["split"] == s] for s in ("train", "validation", "test"))

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vectorizer.fit_transform(train["tokens"])
    X_val, X_test = vectorizer.transform(val["tokens"]), vectorizer.transform(test["tokens"])
    joblib.dump(vectorizer, VECTORIZER_FILE, compress=3)
    print(f"TF-IDF: {X_train.shape[1]:,} features from {X_train.shape[0]:,} training records")

    selection_rows, chosen = [], {}
    for name, grid in CANDIDATES.items():
        best = None
        for params in grid:
            start = time.time()
            model = BUILDERS[name](**params).fit(X_train, train["label"])
            score = f1_score(val["label"], model.predict(X_val), average="macro")
            selection_rows.append({"model": name, "params": json.dumps(params), "val_f1_macro": round(score, 4),
                                   "train_seconds": round(time.time() - start, 1)})
            if best is None or score > best[0]:
                best = (score, params, model)
        chosen[name] = best
        joblib.dump(best[2], MODEL_FILES[name], compress=3)
        print(f"{name:20s} best validation macro F1 {best[0]:.4f} with {best[1]}")
    pd.DataFrame(selection_rows).to_csv(METRICS / "model_selection.csv", index=False)

    # Model choice uses validation evidence only; the test set is touched after this point.
    best_model = max(chosen, key=lambda n: chosen[n][0])

    results, predictions = {}, test[["record_id", "language", "label", "rating", "text"]].copy()
    for name, (val_score, params, model) in chosen.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        results[name] = {
            "params": params,
            "validation_f1_macro": round(val_score, 4),
            "test": evaluate(test["label"], pred),
            "test_by_language": {lang: evaluate(test.loc[test["language"] == lang, "label"],
                                                pred[(test["language"] == lang).to_numpy()])
                                 for lang in LANGUAGES},
        }
    predictions.to_csv(METRICS / "test_predictions.csv", index=False, encoding="utf-8")

    summary = {"best_model_by_validation": best_model,
               "tfidf": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_PARAMS.items()},
               "n_features": int(X_train.shape[1]),
               "split_sizes": {"train": int(len(train)), "validation": int(len(val)), "test": int(len(test))},
               "models": results}
    (METRICS / "model_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print("\nTest set (macro F1):")
    for name, res in results.items():
        langs = "  ".join(f"{lang} {res['test_by_language'][lang]['f1_macro']:.3f}" for lang in LANGUAGES)
        print(f"  {name:20s} {res['test']['f1_macro']:.4f}   acc {res['test']['accuracy']:.4f}   {langs}")
    print(f"Best model (chosen on validation): {best_model}")


if __name__ == "__main__":
    main()
