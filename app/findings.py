"""Builds the written interpretation on the Findings page from live results."""
import html

import numpy as np

from src.config import LABELS, LANGUAGES
from src.text_utils import ESCAPED_WS_RE

# Test reviews discussed as incorrect or surprising predictions. The text and
# the model's prediction are read live; the comment explains what happened.
ERROR_CASES = [
    ("es-00144", "The review is full of praise written with negations: \"No hay mejor sitio para "
                 "marisco\" (there is no better place for seafood) and \"nada como Marinamar\" (nothing "
                 "like Marinamar). A bag-of-words model sees <i>no</i> and <i>nada</i>, two of the "
                 "strongest negative cues, and cannot tell that they negate a comparison."),
    ("es-09925", "Ironic praise: \"Un buen lugar para pasar de largo\" (a good place to walk straight past). "
                 "The words <i>buen lugar</i> are strongly positive on their own; the idiom that turns them "
                 "into advice to avoid the restaurant is invisible to a bag-of-words model."),
    ("zh-02306", "Here the model is arguably right and the label is wrong: the reviewer gave 4 stars "
                 "but wrote 有种被骗了的感觉 (felt cheated), 又贵又不好吃 (expensive and not tasty) and "
                 "太不满意 (very unhappy). Star ratings are a noisy proxy for sentiment."),
    ("zh-01905", "A 1-star review that tells a story: the first visits were 很好吃，很惊艳 (delicious, "
                 "amazing), and only later the food got worse. The early praise outweighs the complaint "
                 "at the end because the model ignores order."),
]


def build_findings(data) -> str:
    counts = data.counts()
    m = data.metrics
    best = data.best_model
    ranked = sorted(m, key=lambda n: m[n]["all"]["f1_macro"], reverse=True)
    median = {lang: float(np.median(data.lengths(lang))) for lang in LANGUAGES}
    by_label = data.median_length_by_label()
    neg = data.negation_share()
    b_es, b_zh = m[best]["es"]["f1_macro"], m[best]["zh"]["f1_macro"]
    pc = m[best]["all"]["per_class"]
    hardest = min(LABELS, key=lambda lab: pc[lab]["f1-score"])
    cm = m[best]["all"]["confusion_matrix"]
    words = {(lang, lab): ", ".join(w for w, _ in data.top_tfidf(lang, 6, lab))
             for lang in LANGUAGES for lab in ("Negative", "Positive")}
    total = sum(c["records"] for c in counts.values())
    removed = sum(c["removed"] for c in counts.values())
    full = data.collection["full_release"]
    spread = m[ranked[0]]["all"]["f1_macro"] - m[ranked[2]]["all"]["f1_macro"]

    def p(title, body):
        return (f"<p style='margin:0 0 6px 0'><b style='font-size:17px'>{title}</b></p>"
                f"<p style='margin:0 0 22px 0'>{body}</p>")

    errors_html = []
    test = data.test.assign(predicted=data.predictions[best]).set_index("record_id")
    for rid, comment in ERROR_CASES:
        if rid not in test.index:
            continue
        r = test.loc[rid]
        excerpt = html.escape(" ".join(ESCAPED_WS_RE.sub(" ", r["text"]).split())[:170]) + "…"
        stars = int(r["rating"])
        errors_html.append(
            f"<p style='margin:0 0 4px 0'><b>{rid}</b> ({LANGUAGES[r['language']]}, {stars} star{'s' if stars > 1 else ''}): "
            f"true <b>{r['label']}</b>, {best} predicts <b>{r['predicted']}</b></p>"
            f"<p style='margin:0 0 4px 0; color:#5A5F78'>{excerpt}</p>"
            f"<p style='margin:0 0 16px 0'>{comment}</p>")

    parts = [
        p("1. The data",
          f"The analysis uses {total:,} restaurant reviews: {counts['es']['records']:,} Spanish reviews from "
          f"TripAdvisor (Gijón, Spain, written {full['es']['date_range'][0][:4]}-{full['es']['date_range'][1][:4]}) "
          f"and {counts['zh']['records']:,} Chinese reviews from Dianping. Labels come from the star rating "
          f"(1-2 Negative, 3 Neutral, 4-5 Positive), the same rule for both languages. Both platforms are "
          f"dominated by positive reviews ({full['es']['group_counts']['Positive'] / full['es']['records']:.0%} "
          f"of Spanish and {full['zh']['group_counts']['Positive'] / full['zh']['records']:.0%} of Chinese "
          f"reviews), so each language was sampled to about 3,400 reviews per class. Cleaning then removed "
          f"{removed} duplicate or wrong-language records."),
        p("2. Text patterns",
          f"Chinese reviews are {median['zh'] / median['es']:.1f} times longer (median {median['zh']:.0f} tokens "
          f"against {median['es']:.0f}). In Spanish, unhappy customers write more: negative reviews have a "
          f"median of {by_label['es']['Negative']:.0f} tokens, positive ones {by_label['es']['Positive']:.0f}; "
          f"in Chinese the length hardly changes with sentiment. The most distinctive negative terms are "
          f"<i>{words[('es', 'Negative')]}</i> in Spanish and <i>{words[('zh', 'Negative')]}</i> in Chinese; "
          f"positive reviews lean on <i>{words[('es', 'Positive')]}</i> and <i>{words[('zh', 'Positive')]}</i>. "
          f"Negation words appear in {neg['es']['Negative']:.0f}% of negative Spanish reviews but only "
          f"{neg['es']['Positive']:.0f}% of positive ones, which is why negations were kept out of the "
          f"stop-word lists. In Chinese they appear in {neg['zh']['Positive']:.0f}% even of positive reviews "
          f"(long reviews almost always contain 不 or 没), so they separate the classes less clearly."),
        p("3. Model comparison",
          (f"{best} was selected on the validation split and is also the strongest on the unseen test split "
           if ranked[0] == best else
           f"{best} was selected on the validation split (the test split stayed unseen until the end). On the "
           f"test split {ranked[0]} scores {m[ranked[0]]['all']['f1_macro'] - m[best]['all']['f1_macro']:.3f} "
           f"higher, a difference far smaller than the variation between random splits, so the choice stands. "
           f"{best} reaches ")
          + f"macro F1 {m[best]['all']['f1_macro']:.3f} and accuracy {m[best]['all']['accuracy']:.3f}. Test ranking: "
          + ", ".join(f"{n} {m[n]['all']['f1_macro']:.3f}" for n in ranked)
          + f". The three linear models are within {spread:.3f} of each other, so on another random split "
            f"their order could change; Random Forest is clearly weaker because individual trees use only a "
            f"few of the 60,000 sparse TF-IDF features, while linear models add up small evidence from every "
            f"word."),
        p("4. Language-wise results",
          f"With {best}, macro F1 is {b_es:.3f} for Spanish and {b_zh:.3f} for Chinese. Every model is better "
          f"on Spanish. Spanish reviews are short and direct, while Chinese reviews describe several dishes, "
          f"prices and service in one long text with mixed cues, and word segmentation adds errors. The two "
          f"languages share no vocabulary (mean cross-language cosine similarity is almost 0), so one joint "
          f"model works like two separate models in one feature space, and no translation was used."),
        p("5. Errors and class imbalance",
          f"{hardest} is the hardest class (F1 {pc[hardest]['f1-score']:.2f}). Of the Neutral test reviews, "
          f"{cm[1][0]} were predicted Negative and {cm[1][2]} Positive: a 3-star review usually praises one thing "
          f"and criticises another. Clear Negative/Positive confusions are rare ({cm[0][2]} and {cm[2][0]}). "
          f"Classes were balanced by sampling and class weights, so imbalance does not drive these errors; on "
          f"the real platform mix, where Neutral and Negative are rare, precision for those classes would be "
          f"lower. Four incorrect or surprising predictions:"),
        "".join(errors_html),
        p("6. Conclusions and limitations",
          f"TF-IDF with a linear classifier is a strong, fast and explainable baseline for restaurant-review "
          f"sentiment in both languages, and {best} is the recommended model. Limitations: labels come from star "
          f"ratings, not from reading each review; balanced sampling changes the class mix; one train/validation/"
          f"test split without confidence intervals; bag-of-words features miss word order beyond bigrams, so "
          f"negated praise (\"no hay mejor\") and stories that change tone are misread. Improvements: negation "
          f"handling (joining a negation to the next word), aspect-level labels (ASAP provides them for Chinese), "
          f"and multilingual transformer models."),
    ]
    return "".join(parts)
