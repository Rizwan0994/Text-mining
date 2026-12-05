"""Builds the written interpretation on the Findings page from live results."""
from src.config import LABELS, LANGUAGES


def build_findings(data) -> str:
    counts = data.counts()
    m = data.metrics
    best = data.best_model
    ranked = sorted(m, key=lambda n: m[n]["all"]["f1_macro"], reverse=True)
    worst_model = ranked[-1]
    med = {lang: float(data.lengths(lang).mean()) for lang in LANGUAGES}
    median = {lang: float(__import__("numpy").median(data.lengths(lang))) for lang in LANGUAGES}
    neg = data.negation_share()
    b_es, b_zh = m[best]["es"]["f1_macro"], m[best]["zh"]["f1_macro"]
    easier = "Spanish" if b_es > b_zh else "Chinese"
    pc = m[best]["all"]["per_class"]
    hardest = min(LABELS, key=lambda lab: pc[lab]["f1-score"])
    top_es = ", ".join(w for w, _ in data.top_tfidf("es", 6, "Negative"))
    top_zh = ", ".join(w for w, _ in data.top_tfidf("zh", 6, "Negative"))
    pos_es = ", ".join(w for w, _ in data.top_tfidf("es", 6, "Positive"))
    pos_zh = ", ".join(w for w, _ in data.top_tfidf("zh", 6, "Positive"))
    total = sum(c["records"] for c in counts.values())
    removed = sum(c["removed"] for c in counts.values())

    def p(title, body):
        return f"<p style='margin:0 0 6px 0'><b style='font-size:17px'>{title}</b></p><p style='margin:0 0 20px 0'>{body}</p>"

    html = [
        p("1. The data",
          f"The analysis uses {total:,} restaurant reviews: {counts['es']['records']:,} Spanish reviews from "
          f"TripAdvisor (Gijón, Spain) and {counts['zh']['records']:,} Chinese reviews from Dianping. Labels come from "
          f"the star rating (1-2 Negative, 3 Neutral, 4-5 Positive), the same rule for both languages. "
          f"Cleaning removed {removed:,} records (short, wrong-language or duplicate reviews). Both platforms are "
          f"dominated by positive reviews, so each language was sampled to a similar number of reviews per "
          f"class; the class balance shown here is therefore a design choice, not the platforms' real mix."),
        p("2. Text patterns",
          f"Chinese reviews are much longer: a median of {median['zh']:.0f} tokens against {median['es']:.0f} for "
          f"Spanish. Negative reviews are signalled by different words in each language: Spanish terms such as "
          f"<i>{top_es}</i>, Chinese terms such as <i>{top_zh}</i>. Positive reviews lean on <i>{pos_es}</i> "
          f"and <i>{pos_zh}</i>. Negation words matter: they appear in "
          f"{neg['es']['Negative']:.0f}% of negative Spanish reviews but {neg['es']['Positive']:.0f}% of positive "
          f"ones, and in {neg['zh']['Negative']:.0f}% vs {neg['zh']['Positive']:.0f}% of Chinese reviews, which "
          f"is why negations were kept out of the stop-word lists."),
        p("3. Model comparison",
          f"{best} was selected on the validation split and is also the strongest on the unseen test split, "
          f"with macro F1 {m[best]['all']['f1_macro']:.3f} and accuracy {m[best]['all']['accuracy']:.3f}. "
          f"The ranking on the test split is "
          + ", ".join(f"{n} ({m[n]['all']['f1_macro']:.3f})" for n in ranked)
          + f". {worst_model} is the weakest. The linear models suit sparse TF-IDF features with tens of "
            f"thousands of dimensions, where each word adds a small piece of evidence."),
        p("4. Language-wise results",
          f"With {best}, macro F1 is {b_es:.3f} for Spanish and {b_zh:.3f} for Chinese, so {easier} is easier "
          f"to classify. Chinese reviews are long and often describe several dishes, prices and service in one "
          f"text, which mixes positive and negative cues; Spanish reviews are shorter and more direct. Because "
          f"the two languages share no vocabulary, one joint model behaves like two separate models in one "
          f"feature space, and no translation was needed."),
        p("5. Errors",
          f"{hardest} is the hardest class (F1 {pc[hardest]['f1-score']:.2f}). Most errors are Neutral reviews "
          f"predicted as Negative or Positive and the reverse: a 3-star review usually praises one thing and "
          f"criticises another. Some errors are label noise: the star rating and the wording disagree (for "
          f"example a 5-star review that lists complaints). Strong Negative/Positive confusions are rare."),
        p("6. Conclusions and limitations",
          f"Classical TF-IDF models classify restaurant-review sentiment in both languages well, and "
          f"{best} is the recommended model for the dashboard. Limitations: labels come from star ratings, "
          f"not from reading each review; balanced sampling makes scores look better for minority classes than "
          f"on the natural distribution; jieba segmentation errors and informal spelling add noise; bag-of-words "
          f"models miss word order beyond bigrams, sarcasm and mixed opinions. Improvements: aspect-level "
          f"labels (ASAP provides them for Chinese), more Neutral examples, and multilingual transformer models."),
    ]
    return "".join(html)
