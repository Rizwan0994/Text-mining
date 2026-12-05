"""Loads the saved dataset, vectorizer and models, and computes everything the
dashboard shows. Nothing here needs an internet connection."""
import json
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (CLEAN_DATASET, CLEANING_REPORT, COLLECTION_LOG, LABELS, LANGUAGES, METRICS,
                        MODEL_FILES, VECTORIZER_FILE)
from src.eda import NEGATIONS
from src.text_utils import detect_language, prepare
from src.train_models import evaluate


def _softmax(scores):
    z = np.exp(scores - scores.max())
    return z / z.sum()


class AppData:
    def __init__(self):
        self.df = pd.read_csv(CLEAN_DATASET, encoding="utf-8")
        self.df["tokens"] = self.df["tokens"].fillna("")
        self.cleaning = json.loads(CLEANING_REPORT.read_text(encoding="utf-8"))
        self.collection = json.loads(COLLECTION_LOG.read_text(encoding="utf-8"))
        self.training = json.loads((METRICS / "model_results.json").read_text(encoding="utf-8"))
        self.vectorizer = joblib.load(VECTORIZER_FILE)
        self.models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
        self.terms = self.vectorizer.get_feature_names_out()
        self.X = self.vectorizer.transform(self.df["tokens"])
        self.best_model = self.training["best_model_by_validation"]
        self._evaluate_models()

    # ---------- dataset ----------
    def counts(self):
        out = {}
        for lang in LANGUAGES:
            sub = self.df[self.df["language"] == lang]
            out[lang] = {
                "records": int(len(sub)),
                "raw": int(self.cleaning["raw_records"].get(lang, 0)),
                "removed": int(sum(v.get(lang, 0) for v in self.cleaning["removed"].values())),
                "classes": {lab: int((sub["label"] == lab).sum()) for lab in LABELS},
            }
        return out

    def removal_table(self):
        names = {"missing_text": "Missing text", "missing_or_unknown_label": "Missing rating / label",
                 "wrong_script": "Wrong script / mostly another language",
                 "english_text_in_spanish": "English text filed as Spanish",
                 "too_short": "Too short (< 3 tokens)",
                 "duplicate_conflicting_label": "Duplicate with conflicting label",
                 "duplicate": "Exact duplicate"}
        return [(names.get(k, k), v.get("es", 0), v.get("zh", 0)) for k, v in self.cleaning["removed"].items()]

    # ---------- text analytics ----------
    def word_frequencies(self, lang, n=20, label=None):
        sub = self.df[self.df["language"] == lang]
        if label:
            sub = sub[sub["label"] == label]
        counter = Counter()
        for tokens in sub["tokens"]:
            counter.update(tokens.split())
        return counter.most_common(n)

    def top_tfidf(self, lang, n=20, label=None):
        mask = (self.df["split"] == "train") & (self.df["language"] == lang)
        if label:
            mask &= self.df["label"] == label
        mask = mask.to_numpy()
        mean = np.asarray(self.X[mask].mean(axis=0)).ravel()
        order = mean.argsort()[::-1][:n]
        return [(self.terms[i], float(mean[i])) for i in order]

    def lengths(self, lang):
        return self.df.loc[self.df["language"] == lang, "n_tokens"].to_numpy()

    def median_length_by_label(self):
        return {lang: {lab: float(self.df[(self.df["language"] == lang) & (self.df["label"] == lab)]["n_tokens"]
                                  .median()) for lab in LABELS} for lang in LANGUAGES}

    def negation_share(self):
        out = {}
        for lang in LANGUAGES:
            sub = self.df[self.df["language"] == lang]
            has = sub["tokens"].apply(lambda t: bool(NEGATIONS[lang] & set(t.split())))
            out[lang] = {lab: float(has[sub["label"] == lab].mean() * 100) for lab in LABELS}
        return out

    def similar(self, text, k=5):
        lang = detect_language(text)
        if lang is None:
            return None, []
        _, tokens = prepare(text, lang)
        q = self.vectorizer.transform([tokens])
        if q.nnz == 0:
            return lang, []
        mask = (self.df["language"] == lang).to_numpy()
        idx = np.flatnonzero(mask)
        sims = cosine_similarity(q, self.X[idx]).ravel()
        order = sims.argsort()[::-1]
        rows = []
        for i in order:
            row = self.df.iloc[idx[i]]
            if row["text"].strip() == text.strip():
                continue
            rows.append({"record_id": row["record_id"], "label": row["label"], "rating": row["rating"],
                         "similarity": float(sims[i]), "text": row["text"]})
            if len(rows) == k:
                break
        return lang, rows

    def cross_language_similarity(self, n=300, seed=0):
        rng = np.random.default_rng(seed)
        a = rng.choice(np.flatnonzero(self.df["language"] == "es"), n, replace=False)
        b = rng.choice(np.flatnonzero(self.df["language"] == "zh"), n, replace=False)
        return float(cosine_similarity(self.X[a], self.X[b]).mean())

    # ---------- models ----------
    def _evaluate_models(self):
        test = self.df[self.df["split"] == "test"]
        X_test = self.X[(self.df["split"] == "test").to_numpy()]
        self.test = test.reset_index(drop=True)
        self.predictions, self.metrics = {}, {}
        for name, model in self.models.items():
            pred = model.predict(X_test)
            self.predictions[name] = pred
            self.metrics[name] = {"all": evaluate(test["label"], pred)}
            for lang in LANGUAGES:
                m = (test["language"] == lang).to_numpy()
                self.metrics[name][lang] = evaluate(test.loc[m, "label"], pred[m])

    def errors(self, model, lang=None):
        t = self.test.assign(predicted=self.predictions[model])
        t = t[t["label"] != t["predicted"]]
        if lang:
            t = t[t["language"] == lang]
        return t

    def predict(self, text):
        lang = detect_language(text)
        if lang is None:
            return None, None, []
        clean, tokens = prepare(text, lang)
        x = self.vectorizer.transform([tokens])
        rows = []
        for name, model in self.models.items():
            label = model.predict(x)[0]
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(x)[0]
                kind = "probability"
            else:
                probs = _softmax(model.decision_function(x)[0])
                kind = "softmax of SVM scores"
            classes = list(model.classes_)
            rows.append({"model": name, "label": label,
                         "scores": {c: float(p) for c, p in zip(classes, probs)}, "kind": kind})
        known = int(x.nnz)
        return lang, {"tokens": tokens, "known_features": known}, rows
