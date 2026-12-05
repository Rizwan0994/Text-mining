"""Builds report/Report.html from the saved results, figures and screenshots.

    python -m report.build_report

Open Report.html in Chrome or Edge and use Print > Save as PDF (A4) to
produce Report.pdf. Edit report/group_details.json for the cover page.
"""
import html
import inspect
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import charts, text_utils, tfidf_similarity, train_models  # noqa: E402
from src.config import (CLEAN_DATASET, CLEANING_REPORT, COLLECTION_LOG, FIGURES, LABELS,  # noqa: E402
                        LANGUAGES, METRICS, ROOT, SOURCES)

HERE = Path(__file__).resolve().parent
E = html.escape
SHORT = {"es": "Spanish", "zh": "Chinese"}
MODEL_NOTES = {
    "Multinomial NB": (
        "A probabilistic model that applies Bayes' rule and assumes words are independent given the class. "
        "It estimates how likely each TF-IDF term is under Negative, Neutral and Positive reviews.",
        "Fast, strong baseline for text; works well with many sparse features and few examples per word.",
        "alpha (additive smoothing)"),
    "Logistic Regression": (
        "A linear model that learns one weight per term and class and turns the weighted sum into class "
        "probabilities with the softmax function. Class weights are balanced.",
        "Usually the strongest linear text classifier, gives probabilities and interpretable word weights.",
        "C (inverse regularisation strength)"),
    "Linear SVM": (
        "A linear support vector machine that finds the hyperplanes with the widest margin between classes "
        "(one-vs-rest for three classes). Class weights are balanced.",
        "Designed for high-dimensional sparse data such as TF-IDF; robust to many irrelevant features.",
        "C (penalty for margin violations)"),
    "Random Forest": (
        "An ensemble of 300 decision trees, each trained on a bootstrap sample with a random subset of "
        "features; the forest votes. Class weights are balanced per bootstrap sample.",
        "A non-linear model that can capture word interactions; a useful contrast to the three linear models.",
        "min_samples_leaf (tree depth control); n_estimators=300, max_features='sqrt'"),
}


def load():
    return {
        "group": json.loads((HERE / "group_details.json").read_text(encoding="utf-8")),
        "collection": json.loads(COLLECTION_LOG.read_text(encoding="utf-8")),
        "cleaning": json.loads(CLEANING_REPORT.read_text(encoding="utf-8")),
        "eda": json.loads((METRICS / "eda_summary.json").read_text(encoding="utf-8")),
        "models": json.loads((METRICS / "model_results.json").read_text(encoding="utf-8")),
        "sim": json.loads((METRICS / "tfidf_similarity.json").read_text(encoding="utf-8")),
        "selection": pd.read_csv(METRICS / "model_selection.csv"),
        "pred": pd.read_csv(METRICS / "test_predictions.csv"),
        "clean": pd.read_csv(CLEAN_DATASET, encoding="utf-8"),
    }


def evaluation_figures(d):
    """Model comparison and confusion-matrix figures for the report."""
    charts.setup_fonts()
    res = d["models"]["models"]
    best = d["models"]["best_model_by_validation"]
    ranked = sorted(res, key=lambda n: res[n]["test"]["f1_macro"], reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    charts.model_scores(axes[0], ranked, [res[n]["test"]["f1_macro"] for n in ranked], best,
                        title="Test macro F1 (selected model highlighted)")
    charts.dumbbell(axes[1], ranked, [res[n]["test_by_language"]["es"]["f1_macro"] for n in ranked],
                    [res[n]["test_by_language"]["zh"]["f1_macro"] for n in ranked], "Spanish", "Chinese",
                    title="Every model is better on Spanish")
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, scope, title in zip(axes, ("all", "es", "zh"), ("Both languages", "Spanish", "Chinese")):
        cm = res[best]["test"]["confusion_matrix"] if scope == "all" else \
            res[best]["test_by_language"][scope]["confusion_matrix"]
        charts.confusion(ax, cm, title=f"{best}: {title}")
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_best_model.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, name in zip(axes, res):
        charts.confusion(ax, res[name]["test"]["confusion_matrix"], title=name)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion_all_models.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def table(headers, rows, cls=""):
    head = "".join(f"<th>{E(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def fig(path, caption, width="100%"):
    rel = Path("..") / Path(path).relative_to(ROOT) if Path(path).is_absolute() else path
    return (f"<figure><img src='{rel.as_posix()}' style='width:{width}'>"
            f"<figcaption>{caption}</figcaption></figure>")


def code(title, obj, max_lines=40):
    src = inspect.getsource(obj).splitlines()
    shown = "\n".join(src[:max_lines]) + ("\n    ..." if len(src) > max_lines else "")
    module = inspect.getmodule(obj).__name__.replace(".", "/") + ".py"
    return f"<div class='excerpt'><p class='code-title'>{E(title)} <span>({module})</span></p><pre>{E(shown)}</pre></div>"


def short(text, n=220):
    t = " ".join(text_utils.ESCAPED_WS_RE.sub(" ", str(text)).split())
    return E(t[:n] + ("…" if len(t) > n else ""))


def build(d):
    g, col, cln, eda, mr, sim = d["group"], d["collection"], d["cleaning"], d["eda"], d["models"], d["sim"]
    res, best = mr["models"], mr["best_model_by_validation"]
    ranked = sorted(res, key=lambda n: res[n]["test"]["f1_macro"], reverse=True)
    full = col["full_release"]
    L = eda["languages"]
    total = sum(L[x]["records"] for x in L)
    removed = {k: v for k, v in cln["removed"].items()}
    removed_total = {lang: sum(v[lang] for v in removed.values()) for lang in LANGUAGES}
    date = col["collected_at_utc"][:10]
    top_test = ranked[0]
    b = res[best]["test"]
    pc = b["per_class"]
    cm = b["confusion_matrix"]

    students = "".join(f"<tr><td>{E(s['name'])}</td><td>{E(s['roll_number'])}</td><td>{E(s['section'])}</td></tr>"
                       for s in g["students"])
    cover = f"""
<section class="cover">
  <div class="band"></div>
  <p class="course">1. Cover page &middot; {E(g['course'])} semester project report</p>
  <h1>{E(g['project_title'])}</h1>
  <p class="sub">{E(g['subtitle'])}</p>
  <table class="cover-table"><tbody>
    <tr><th>Group number</th><td>{E(g['group_number'])}</td></tr>
    <tr><th>Instructor</th><td>{E(g['instructor'])}</td></tr>
    <tr><th>Submission date</th><td>{E(g['submission_date'])}</td></tr>
    <tr><th>Source code</th><td>{E(g['repository'])}</td></tr>
  </tbody></table>
  <table class="students"><thead><tr><th>Student</th><th>Roll number</th><th>Section</th></tr></thead>
  <tbody>{students}</tbody></table>
</section>"""

    # ---------------- 2-3
    problem = f"""
<h2>2. Problem statement</h2>
<p><b>Domain.</b> Online restaurant reviews. Diners describe food, service, prices and atmosphere in free
text and add a 1-5 star rating. Restaurants, food-delivery platforms and tourism offices receive these
reviews in many languages.</p>
<p><b>Problem.</b> A restaurant group or a platform team that operates in Spain and in China cannot read
thousands of Spanish and Chinese reviews by hand, and the star rating alone does not explain <i>why</i>
customers are unhappy or how opinions differ between the two markets. Reviews must be grouped automatically
into Negative, Neutral and Positive, and the language-specific patterns behind them must be visible.</p>
<p><b>Intended users and decisions.</b> Customer-experience and marketing analysts. The dashboard supports
decisions such as: which recurring complaints (price, waiting time, staff) to address first in each market;
which incoming reviews to route to a manager because they are negative; whether a single multilingual
classifier is accurate enough to monitor both markets, and where it is unreliable (Neutral reviews).</p>
<p><b>Purpose of the system.</b> An offline analytical system that collects real reviews in two languages,
cleans and explores them, represents them with TF-IDF, trains and compares four sentiment models, and presents
the actual results in a desktop dashboard that can also classify new text.</p>

<h2>3. Objectives</h2>
<ol>
<li>Collect real, labelled restaurant reviews in Spanish and Chinese (Mandarin) from identifiable sources and
document their origin, fields, labels and missing values.</li>
<li>Clean the text (missing, duplicate and irrelevant records, encoding, links, punctuation, accents) while
keeping negations, and explore it per language.</li>
<li>Tokenise both languages, build a TF-IDF representation, report the top terms and demonstrate cosine
similarity between reviews.</li>
<li>Train and tune four classifiers (Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest)
with a train/validation/test strategy that avoids leakage, and compare them with accuracy, precision, recall,
F1, macro F1 and confusion matrices, overall and per language.</li>
<li>Build an offline desktop dashboard that shows the dataset, the text analytics, the sentiment analytics, the
model evaluation and the written findings, and classifies user-entered text with all four models.</li>
</ol>"""

    # ---------------- 4 data
    clean = d["clean"]
    picks = clean[clean["n_tokens"].between(8, 60)].groupby(["language", "rating"]).head(1)
    picks = picks.sort_values(["language", "rating"], key=lambda c: c.map({"es": 0, "zh": 1}) if c.name == "language" else c)
    sample_rows = [[r.record_id, SHORT[r.language], r.rating, r.label,
                    f"<span class='{r.language}'>{short(r.text, 160)}</span>"]
                   for r in picks.itertuples()]
    star_rows = [[f"{s} star{'s' if s > 1 else ''}", f"{full['es']['star_counts'].get(str(s), 0):,}",
                  f"{full['zh']['star_counts'].get(str(s), 0):,}",
                  "Negative" if s <= 2 else "Neutral" if s == 3 else "Positive"] for s in range(1, 6)]
    clean_counts = [[lab, f"{L['es']['class_counts'][lab]:,}", f"{L['zh']['class_counts'][lab]:,}",
                     f"{L['es']['class_counts'][lab] + L['zh']['class_counts'][lab]:,}"] for lab in LABELS]
    miss = cln["missing_values_raw"]
    data_sec = f"""
<h2>4. Data sources and description</h2>
<h3>4.1 Sources</h3>
{table(["", "Spanish", "Chinese (Mandarin)"], [
    ["Dataset", E(SOURCES['es']['name']), E(SOURCES['zh']['name'])],
    ["Original website", "TripAdvisor (tripadvisor.com / tripadvisor.es)", "Dianping (dianping.com), Meituan's review app"],
    ["Download URL", f"<a>{E(SOURCES['es']['repo'])}</a><br>file Gijón.zip, MD5 1f43c25c039625073eb4139c4e455def",
     "<br>".join(f"<a>{E(u)}</a>" for u in SOURCES['zh']['files'])],
    ["Per-review URL", "Kept: every Spanish record has its public TripAdvisor review page in <code>source_url</code>",
     "Not published in ASAP; the review id is kept in <code>source_review_id</code>"],
    ["Review period", f"{full['es']['date_range'][0]} to {full['es']['date_range'][1]}", "Not published (collected for the NAACL 2021 paper)"],
    ["Licence", E(SOURCES['es']['license']), E(SOURCES['zh']['license'])],
    ["Records in release", f"{full['es']['records_in_file_all_languages']:,} (all languages), {full['es']['records']:,} in Spanish",
     f"{full['zh']['records']:,}"],
])}
<p><b>Collection date and method.</b> Both releases were downloaded on {date} (UTC) by
<code>src/collect_data.py</code>: the Chinese CSV files over HTTPS from the authors' GitHub repository, the
Spanish file from Zenodo (checked against the published MD5). The script records the date, URLs, sizes and
SHA-256 checksums in <code>data/raw/collection_log.json</code>.</p>
<p><b>Website restrictions and terms.</b> The terms of use of both TripAdvisor and Dianping forbid automated
scraping, so no website was scraped. We use the research releases that the dataset authors published for
academic use under open licences (CC BY 4.0 and Apache 2.0), and we cite them. <b>Privacy:</b> TripAdvisor user
ids and image links were not kept and the <code>users.pkl</code> file was never opened; ASAP contains no user
information. Review texts are public opinions about businesses.</p>

<h3>4.2 Sampling and size</h3>
<p>Both platforms are dominated by positive reviews
({full['es']['group_counts']['Positive'] / full['es']['records']:.0%} of Spanish and
{full['zh']['group_counts']['Positive'] / full['zh']['records']:.0%} of Chinese reviews are 4-5 stars). To give
the models enough Negative and Neutral examples and to keep the two languages comparable, at most
3,400 reviews per sentiment group and language were drawn at random (seed 42). Only reviews tagged
<code>es</code> were used from the Gijón file ({full['es']['excluded_not_spanish']:,} reviews in English,
French and other languages were excluded).</p>
{table(["Star rating", "Spanish (full release)", "Chinese (full release)", "Label"], star_rows, "narrow")}
<p>Records per language: <b>{col['raw_records']['es']:,} Spanish</b> and <b>{col['raw_records']['zh']:,}
Chinese</b> raw records; after cleaning <b>{L['es']['records']:,}</b> and <b>{L['zh']['records']:,}</b>
({total:,} in total).</p>

<h3>4.3 Fields</h3>
{table(["Field", "Meaning"], [
    ["<code>record_id</code>", "Our id: <code>es-00000</code> or <code>zh-00000</code>"],
    ["<code>language</code>", "<b>Language field</b>: <code>es</code> Spanish or <code>zh</code> Chinese, set for every record"],
    ["<code>text</code>", "<b>Original text field</b>. Spanish: review title + text (title dropped when it only repeats the start of the text, "
                         f"{full['es'].get('title_repeated_in_text', 0)} cases). Chinese: review text"],
    ["<code>rating</code>", "Star rating 1-5 (TripAdvisor stores 10-50, divided by 10)"],
    ["<code>label</code>", "Sentiment derived from the rating (clean dataset)"],
    ["<code>source_review_id</code>, <code>restaurant_id</code>, <code>review_date</code>, <code>source_url</code>, <code>source_file</code>",
     "Metadata for provenance"],
    ["<code>text_clean</code>, <code>tokens</code>, <code>n_chars</code>, <code>n_tokens</code>, <code>split</code>",
     "Added by cleaning (clean dataset only)"],
])}
<p><b>Missing values.</b> No record has missing text, rating or label. Metadata is missing by design for
Chinese: <code>restaurant_id</code> and <code>review_date</code> are empty for all {miss['restaurant_id']:,}
Chinese records because ASAP does not publish them. ASAP also includes 18 aspect-level labels, which were not
used.</p>

<h3>4.4 Labels</h3>
<p>Labels were not annotated by hand; they are obtained from the reviewer's own star rating with one rule for
both languages: <b>1-2 stars = Negative, 3 stars = Neutral, 4-5 stars = Positive</b>. Negative means the
reviewer was dissatisfied overall, Neutral means a mixed or average experience, Positive means satisfied. The
same definitions are used in training, evaluation and the dashboard. Quality check: we read the misclassified
test reviews (section 6.6) and found that some ratings disagree with the text, so the labels contain some
noise.</p>
<p><b>Class distribution after cleaning</b></p>
{table(["Class", "Spanish", "Chinese", "Total"], clean_counts, "narrow")}
<h3>4.5 Sample records (one per star rating and language)</h3>
{table(["Record", "Language", "Stars", "Label", "Text"], sample_rows, "samples")}
<p>Submitted files: raw data in <code>data/raw/</code> (<code>spanish_raw.csv</code>, <code>chinese_raw.csv</code>,
<code>collection_log.json</code>), cleaned data in <code>data/processed/clean_dataset.csv</code> with
<code>cleaning_report.json</code>.</p>"""

    # ---------------- 5 methodology
    rem_rows = [[k.replace("_", " ").capitalize(), v["es"], v["zh"]] for k, v in removed.items()]
    rem_rows.append(["<b>Total removed</b>", f"<b>{removed_total['es']}</b>", f"<b>{removed_total['zh']}</b>"])
    sel = d["selection"]
    sel_rows = []
    for name in res:
        part = sel[sel["model"] == name]
        tried = ", ".join(
            f"{_param_label(json.loads(p))}: {v:.3f}" for p, v in zip(part["params"], part["val_f1_macro"]))
        sel_rows.append([name, E(tried), E(_param_label(res[name]["params"]))])
    model_rows = [[f"<b>{n}</b>", E(MODEL_NOTES[n][0]), E(MODEL_NOTES[n][1]), E(MODEL_NOTES[n][2])] for n in res]
    tf = mr["tfidf"]
    method = f"""
<h2>5. Methodology</h2>
<p>The pipeline is five scripts run in order by <code>python run_pipeline.py</code>; every number in this report
is produced by them.</p>
<h3>5.1 Data cleaning</h3>
<ul>
<li><b>Encoding:</b> HTML entities are decoded, text is Unicode-normalised (NFKC: full-width Chinese digits and
Latin letters become standard forms), zero-width and control characters are removed, and literal
<code>\\n</code> sequences found in the ASAP files are replaced by spaces ({cln['encoding_repaired']['zh']:,}
Chinese and {cln['encoding_repaired']['es']:,} Spanish records changed).</li>
<li><b>Links and noise:</b> URLs, e-mail addresses, @mentions and digits are removed; punctuation, symbols
and emoji become spaces. Patterns use ASCII classes only, because Chinese has no spaces and a pattern such as
<code>\\S+</code> would swallow the rest of a review.</li>
<li><b>Lower-casing and accents:</b> Spanish text is lower-cased and accents are removed (<i>también</i> and
<i>tambien</i> are both written by users); <i>ñ</i> is a separate letter and is kept.</li>
<li><b>Negations are preserved:</b> they are excluded from the stop-word lists (Spanish <i>no, ni, nunca, sin,
tampoco, nada, ningún</i>; Chinese 不, 没, 没有, 别, 无, 未, 非) because they reverse sentiment.</li>
<li><b>Stop words:</b> short custom lists of function words per language, plus very frequent restaurant words
in Chinese (店 shop, 吃 eat).</li>
<li><b>Missing text</b> and <b>missing labels</b> are removed (none found).</li>
<li><b>Irrelevant entries:</b> records whose letters are mostly in another script, Spanish records written in
English, and records with fewer than 3 tokens after cleaning.</li>
<li><b>Duplicates:</b> exact duplicates of the cleaned text are removed; if copies had different labels all of
them would be removed (none found).</li>
</ul>
{table(["Reason", "Spanish", "Chinese"], rem_rows, "narrow")}
<h3>5.2 Tokenisation and language handling</h3>
<p>Spanish separates words with spaces and is tokenised with a regular expression for Latin words. Chinese has
no spaces, so the <b>jieba</b> word segmenter splits each review into words (for example 服务员 / 很 / 热情). Both
token streams are stored space-separated so one TF-IDF vectorizer can read them.</p>
<p><b>Multilingual strategy: joint representation, no translation.</b> Both languages are represented jointly
in one TF-IDF space and one classifier per model type is trained on both. Because Chinese characters and
Latin words never coincide, the vocabulary splits into {sim['vocabulary_by_language']['es']:,} Spanish and
{sim['vocabulary_by_language']['zh']:,} Chinese features, and the mean cosine similarity between a Spanish and
a Chinese review is {sim['cross_language_mean_similarity']:.6f}. In practice the joint model behaves like two
separate models sharing one file, which keeps the dashboard simple (one vectorizer, four model files) and
allows language-wise evaluation. Translation into a common language was not used: the dashboard must work
offline, machine translation for Chinese reviews would need an online service or a large model, and
translation changes meaning in ways that matter for sentiment (for example 不错, literally "not wrong", means
"good", and Spanish <i>no está mal</i> would be translated with a negation).</p>
<h3>5.3 Exploratory analysis</h3>
<p><code>src/eda.py</code> computes counts per language and class, text length in characters and tokens,
word frequencies per language and class, and the share of reviews that contain a negation word; results are in
<code>outputs/metrics/eda_summary.json</code> and <code>outputs/figures/</code>.</p>
<h3>5.4 TF-IDF representation</h3>
<p>Term frequency-inverse document frequency weights a term by how often it occurs in a review and how rare it
is across reviews, so words such as <i>comida</i> or 味道 that occur everywhere get low weight and distinctive
words get high weight. Settings: unigrams and bigrams (bigrams keep pairs such as <i>no volveremos</i> and
不 好吃), <code>min_df={tf['min_df']}</code>, <code>max_df={tf['max_df']}</code>, sublinear term frequency,
at most {tf['max_features']:,} features, L2-normalised vectors. <b>The vectorizer is fitted on the training
split only</b> and then applied to validation and test, so no vocabulary or IDF statistics leak from the
evaluation data.</p>
<h3>5.5 Cosine similarity</h3>
<p>Because the vectors are L2-normalised, the cosine similarity of two reviews is the dot product of their
TF-IDF vectors (1 = same weighted words, 0 = no shared terms). <code>src/tfidf_similarity.py</code> finds, for
test reviews, the most similar training reviews, and the dashboard does the same for any text typed by the
user.</p>
<h3>5.6 The four models</h3>
<p>All four models use the same features: the {mr['n_features']:,}-dimensional TF-IDF vectors of section 5.4.</p>
{table(["Model", "How it works", "Why it was selected", "Tuned hyper-parameter"], model_rows, "models")}
<h3>5.7 Training, validation and testing</h3>
<p>The cleaned data was split once, stratified by language and label, into <b>70% training
({mr['split_sizes']['train']:,}), 15% validation ({mr['split_sizes']['validation']:,}) and 15% test
({mr['split_sizes']['test']:,})</b>. Each candidate setting was trained on the training split and scored on
the validation split by macro F1; the best setting per model was kept, and the overall best model was chosen
by validation macro F1. Only then were all four final models evaluated once on the test split, which was never
used for any choice.</p>
{table(["Model", "Validation macro F1 for each candidate", "Selected"], sel_rows, "models")}
<h3>5.8 Evaluation</h3>
<p>Accuracy, macro-averaged precision, recall and F1, weighted F1, per-class precision/recall/F1 and confusion
matrices are computed on the test split, overall and separately for Spanish and Chinese. <b>Macro F1</b> is the
main metric because it weights the three classes equally, so a model cannot score well by ignoring the hardest
class.</p>"""

    # ---------------- 6 results
    comp_rows = []
    for n in ranked:
        t = res[n]["test"]
        comp_rows.append([("<b>" + n + "</b>" if n == best else n), f"{res[n]['validation_f1_macro']:.3f}",
                          f"{t['accuracy']:.3f}", f"{t['precision_macro']:.3f}", f"{t['recall_macro']:.3f}",
                          f"{t['f1_macro']:.3f}", f"{t['f1_weighted']:.3f}"])
    lang_rows = []
    for n in ranked:
        row = [n]
        for lang in LANGUAGES:
            t = res[n]["test_by_language"][lang]
            row += [f"{t['accuracy']:.3f}", f"{t['f1_macro']:.3f}"]
        lang_rows.append(row)
    class_rows = [[lab, f"{pc[lab]['precision']:.2f}", f"{pc[lab]['recall']:.2f}", f"{pc[lab]['f1-score']:.2f}",
                   int(pc[lab]['support'])] for lab in LABELS]
    by_label = {lang: L[lang]["median_tokens_by_label"] for lang in LANGUAGES}
    neg = {lang: L[lang]["negation_share_by_label"] for lang in LANGUAGES}
    sim_html = ""
    for lang in LANGUAGES:
        ex = sim["examples"][lang][0]
        rows = [[f"{n['similarity']:.3f}", n["label"], f"<span class='{lang}'>{short(n['text'], 150)}</span>"]
                for n in ex["neighbours"][:5]]
        sim_html += (f"<p><b>{LANGUAGES[lang]} query</b> ({ex['query']['record_id']}, {ex['query']['label']}): "
                     f"<span class='{lang}'>{short(ex['query']['text'], 200)}</span></p>"
                     + table(["Cosine", "Label", "Most similar training reviews"], rows, "sim"))
    pred = d["pred"].set_index("record_id")
    from app.findings import ERROR_CASES
    err_html = ""
    for rid, comment in ERROR_CASES:
        r = pred.loc[rid]
        err_html += (f"<div class='err'><p><b>{rid}</b>, {LANGUAGES[r['language']]}, {int(r['rating'])} "
                     f"star{'s' if r['rating'] > 1 else ''}: true <b>{r['label']}</b>, {best} predicted "
                     f"<b>{r[best]}</b></p><p class='quote {r['language']}'>{short(r['text'], 260)}</p>"
                     f"<p>{comment}</p></div>")
    shots = HERE / "screenshots"
    results = f"""
<h2>6. Results and discussion</h2>
<h3>6.1 Exploratory analysis</h3>
{fig(FIGURES / 'eda_sentiment_by_language.png', 'Figure 1. Class distribution per language after sampling and cleaning.', '80%')}
{fig(FIGURES / 'eda_text_length.png', 'Figure 2. Review length in tokens per language and median length per class.')}
<p><b>Length.</b> Chinese reviews are much longer than Spanish ones (median {L['zh']['tokens']['50%']:.0f}
against {L['es']['tokens']['50%']:.0f} tokens). In Spanish, dissatisfied customers write more: the median
negative review has {by_label['es']['Negative']:.0f} tokens and the median positive one
{by_label['es']['Positive']:.0f}. In Chinese the length barely changes with sentiment
({by_label['zh']['Negative']:.0f}, {by_label['zh']['Neutral']:.0f} and {by_label['zh']['Positive']:.0f}).</p>
<div class="two">{fig(FIGURES / 'eda_top_words_es.png', 'Figure 3a. Most frequent Spanish tokens.')}
{fig(FIGURES / 'eda_top_words_zh.png', 'Figure 3b. Most frequent Chinese tokens.')}</div>
<p><b>Common terms.</b> The Spanish vocabulary has {L['es']['vocabulary_size']:,} distinct tokens and the
Chinese one {L['zh']['vocabulary_size']:,}. In both languages the most frequent words are about the food
(<i>comida</i>, 味道), quality and price (<i>calidad, precio</i>) and service (<i>servicio</i>, 服务员), and a
negation is among the top two words (<i>no</i>; 不).</p>
{fig(FIGURES / 'eda_negation_share.png', 'Figure 4. Share of reviews with at least one negation word, per class.', '75%')}
<p><b>Negations.</b> In Spanish a negation appears in {neg['es']['Negative']:.0%} of negative reviews but only
{neg['es']['Positive']:.0%} of positive ones, a strong signal that justifies keeping negations. In Chinese the
signal is weaker ({neg['zh']['Negative']:.0%} against {neg['zh']['Positive']:.0%}) because long reviews almost
always contain 不 or 没 somewhere, often in positive expressions such as 不错 (good).</p>

<h3>6.2 Top TF-IDF terms</h3>
<div class="two">{fig(FIGURES / 'tfidf_top_terms_es.png', 'Figure 5a. Highest mean TF-IDF weight, Spanish training reviews.')}
{fig(FIGURES / 'tfidf_top_terms_zh.png', 'Figure 5b. Highest mean TF-IDF weight, Chinese training reviews.')}</div>
{table(["Language", "Negative reviews", "Positive reviews"], [[LANGUAGES[lang],
        f"<span class='{lang}'>" + E(", ".join(t for t, _ in sim['top_terms_by_label'][lang]['Negative'][:8])) + "</span>",
        f"<span class='{lang}'>" + E(", ".join(t for t, _ in sim['top_terms_by_label'][lang]['Positive'][:8])) + "</span>"]
       for lang in LANGUAGES], "narrow")}
<p>Per class, negative Spanish reviews are dominated by <i>no, ni, mal, sin, nada</i> and positive ones by
<i>buena, calidad, excelente</i>; in Chinese, negative reviews by 不, 没有, 服务员 (complaints about staff)
and positive ones by 很, 不错, 好吃 (very, good, tasty).</p>

<h3>6.3 Cosine similarity</h3>
{sim_html}
<p><b>Interpretation.</b> The most similar reviews share the specific words of the query (for the Spanish
example: rude waiters, <i>camareros desagradables</i>), and they usually share its sentiment. Over the whole
test split, the most similar training review has the same label for {sim['neighbour_agreement']['es']:.0%} of
Spanish and {sim['neighbour_agreement']['zh']:.0%} of Chinese reviews (chance is about 33%). Similarities are
low in absolute terms (mean best match {sim['mean_top1_similarity']['es']:.2f} for Spanish and
{sim['mean_top1_similarity']['zh']:.2f} for Chinese) because reviews share few exact words; the long Chinese
reviews about different dishes and places are matched mainly on topic (wedding banquets, seafood restaurants)
rather than on sentiment, which is why similarity alone is a weak classifier and trained models are needed.
Spanish-Chinese similarity is {sim['cross_language_mean_similarity']:.6f} (no shared terms).</p>

<h3>6.4 Model comparison</h3>
{table(["Model", "Validation macro F1", "Accuracy", "Precision (macro)", "Recall (macro)", "Macro F1", "Weighted F1"], comp_rows)}
<p class="note">Test split, {b['support']:,} reviews, both languages. The model in bold was selected on the
validation split.</p>
{fig(FIGURES / 'model_comparison.png', 'Figure 6. Test macro F1 overall and per language.')}
<p><b>Best model.</b> {best} had the highest validation macro F1 ({res[best]['validation_f1_macro']:.3f}) and
was selected before the test set was used. On the test split it reaches macro F1 {b['f1_macro']:.3f} and
accuracy {b['accuracy']:.3f}.{'' if top_test == best else f" {top_test} scores {res[top_test]['test']['f1_macro']:.3f} on the test split, {res[top_test]['test']['f1_macro'] - b['f1_macro']:.3f} higher; this difference is smaller than the change one could expect from a different random split, so the validation-based choice is kept and the linear models are reported as practically tied."}
Random Forest is clearly the weakest ({res['Random Forest']['test']['f1_macro']:.3f}): each tree sees only a
few of the {mr['n_features']:,} sparse features, whereas the linear models add up small pieces of evidence
from every word.</p>

<h3>6.5 Language-wise results and confusion matrices</h3>
{table(["Model", "Spanish accuracy", "Spanish macro F1", "Chinese accuracy", "Chinese macro F1"], lang_rows, "narrow")}
<p>Every model performs better on Spanish (about {res[best]['test_by_language']['es']['f1_macro']:.2f} macro
F1) than on Chinese (about {res[best]['test_by_language']['zh']['f1_macro']:.2f}). Spanish reviews are short and
direct; Chinese reviews are long, describe several dishes, prices and service with mixed opinions, and depend
on word segmentation, which introduces errors.</p>
{fig(FIGURES / 'confusion_best_model.png', f'Figure 7. Confusion matrices of {best} on the test split (count and share of each true class).')}
{table(["Class", "Precision", "Recall", "F1", "Test reviews"], class_rows, "narrow")}
<p><b>Neutral is the hardest class</b> (F1 {pc['Neutral']['f1-score']:.2f} against
{pc['Negative']['f1-score']:.2f} and {pc['Positive']['f1-score']:.2f}). Of {sum(cm[1]):,} Neutral test
reviews, {cm[1][0]} were predicted Negative and {cm[1][2]} Positive: a 3-star review usually praises one thing
and criticises another. Opposite errors are rare: {cm[0][2]} Negative reviews predicted Positive and {cm[2][0]}
Positive reviews predicted Negative.</p>
{fig(FIGURES / 'confusion_all_models.png', 'Figure 8. Confusion matrices of all four models (both languages).')}

<h3>6.6 Incorrect and surprising predictions</h3>
{err_html}
<h3>6.7 Class imbalance, translation and limits of the comparison</h3>
<p><b>Class imbalance.</b> The platforms are 71-79% positive. Balanced sampling and balanced class weights
remove this imbalance from training and evaluation, which is why accuracy and macro F1 are almost equal. On the
natural distribution accuracy would rise (most reviews would be easy positives) but precision for Negative and
especially Neutral would fall, because more positive reviews would be mistaken for them. Chinese Negative is the
smallest group ({L['zh']['class_counts']['Negative']:,} reviews) because the whole ASAP release only contains
{full['zh']['group_counts']['Negative']:,} negative reviews.</p>
<p><b>Translation.</b> Not used, so it causes no effects here; section 5.2 explains why and how translation
could change sentiment.</p>
<p><b>Limitations of the comparison.</b> One random split and no confidence intervals: the 0.01 differences
between the linear models are within split-to-split variation. Labels come from star ratings, not from reading
each review, so part of the measured error is label noise. Hyper-parameter grids are small. The two languages
come from different platforms and cities, so language differences are mixed with platform differences.</p>

<h3>6.8 Dashboard screenshots</h3>
<p>Screenshots of the running offline application (section 7); every chart and number is computed when the
application starts.</p>
{fig(shots / '1_dataset_summary.png', 'Figure 9. Dataset summary: totals, classes per language, removed records and the review explorer.')}
{fig(shots / '2_text_analytics.png', 'Figure 10. Text analytics: word frequencies and top TF-IDF terms by language and class.')}
{fig(shots / '3_sentiment.png', 'Figure 11. Sentiment analytics: classification of user-entered text by all four models.')}
{fig(shots / '4_model_evaluation.png', 'Figure 12. Model evaluation: comparison table and charts.')}
{fig(shots / '5_findings.png', 'Figure 13. Findings: written interpretation computed from the results.')}"""

    # ---------------- 7 app & code
    from app import backend
    app_sec = f"""
<h2>7. Desktop application and code</h2>
<h3>7.1 The offline dashboard</h3>
<p>A desktop application built with <b>PySide6</b> (Qt for Python) and Matplotlib. It needs no internet
connection: it reads the saved clean dataset, the saved TF-IDF vectorizer and the four saved model files, and
computes every table and chart when it starts. Fonts (Figtree, Noto Sans SC for Chinese) and icons (Lucide)
are bundled so it looks the same on every computer. Start it with <code>python -m app.main</code>.</p>
{table(["Section", "What it shows"], [
    ["Dataset summary", "Total records, records per language, removed records by reason, sentiment classes per language, and a searchable, filterable table of all reviews"],
    ["Text analytics", "Word frequencies and top TF-IDF terms per language and class, review-length distribution, median length by class, and cosine-similarity search for any text"],
    ["Sentiment", "Classification of user-entered Spanish or Chinese text by all four models with class scores, language-wise sentiment distribution, negation comparison and star ratings"],
    ["Model evaluation", "Comparison table of the four models (overall and per language), macro F1 charts, a labelled confusion matrix for any model and language, per-class interpretation and the list of misclassified test reviews"],
    ["Findings", "Written explanation of the main findings, error examples and conclusions, with numbers filled in from the live results"],
])}
<h3>7.2 Implementation structure</h3>
<pre class="tree">Text-mining/
  run_pipeline.py          runs steps 1-5
  src/config.py            paths, sources, labels, random seed
  src/text_utils.py        cleaning, tokenisation, language detection (shared with the app)
  src/collect_data.py      step 1  data collection
  src/clean_data.py        step 2  cleaning and train/validation/test split
  src/eda.py               step 3  exploratory analysis and figures
  src/train_models.py      step 4  TF-IDF, model selection, test evaluation
  src/tfidf_similarity.py  step 5  top TF-IDF terms and cosine similarity
  src/charts.py            chart drawing used by the figures and the app
  app/main.py              window, navigation       app/backend.py   loads files, computes results
  app/pages.py             the five pages           app/findings.py  written interpretation
  data/raw/  data/processed/  models/  outputs/  report/</pre>
<h3>7.3 Labelled code excerpts</h3>
{code("Excerpt 1. Cleaning one record", text_utils.clean_text)}
{code("Excerpt 2. Tokenisation for Spanish and Chinese", text_utils.tokenize)}
{code("Excerpt 3. Leakage-free TF-IDF and model selection on the validation split", train_models.main, 34)}
{code("Excerpt 4. Cosine similarity search", tfidf_similarity.nearest)}
{code("Excerpt 5. Classifying user text in the dashboard", backend.AppData.predict)}
<h3>7.4 Source code and files</h3>
<p>Complete source code: <b>{E(g['repository'])}</b>. Trained models in <code>models/</code>
(<code>tfidf_vectorizer.joblib</code> and one file per model), evaluation outputs in
<code>outputs/metrics/</code> (<code>model_results.json</code>, <code>model_selection.csv</code>,
<code>test_predictions.csv</code>, <code>eda_summary.json</code>, <code>tfidf_similarity.json</code>),
figures in <code>outputs/figures/</code>, screenshots in <code>report/screenshots/</code>. The README lists the
commands to reproduce everything; the random seed is fixed (42), and a second run produced identical
files.</p>"""

    # ---------------- 8-9
    concl = f"""
<h2>8. Conclusion</h2>
<p><b>Main findings.</b> {total:,} real restaurant reviews in Spanish and Chinese were collected, cleaned and
analysed. Chinese reviews are {L['zh']['tokens']['50%'] / L['es']['tokens']['50%']:.1f} times longer than
Spanish ones; negative Spanish reviews are longer than positive ones; negation words are a strong negative
signal in Spanish and a weaker one in Chinese. Classical TF-IDF models classify the three sentiment classes
with macro F1 around {b['f1_macro']:.2f} overall, about {res[best]['test_by_language']['es']['f1_macro']:.2f}
for Spanish and {res[best]['test_by_language']['zh']['f1_macro']:.2f} for Chinese.</p>
<p><b>Strongest model.</b> {best} (selected on validation; test macro F1 {b['f1_macro']:.3f}). Linear SVM and
Multinomial Naive Bayes are practically as good; Random Forest is clearly weaker.</p>
<p><b>Strengths.</b> Real, documented and licensed data in two very different languages; one consistent
labelling rule; a leakage-free evaluation with a held-out test set; language-wise results; a fast, explainable
model; and an offline dashboard that recomputes every result and classifies new text.</p>
<p><b>Limitations.</b> Labels from star ratings contain noise; Neutral reviews are inherently ambiguous;
bag-of-words features miss word order, irony and negated praise; balanced sampling differs from the real
platform mix; one split without confidence intervals; different platforms per language.</p>
<p><b>Possible improvements.</b> Negation handling (attach a negation to the following word), character
n-grams for Chinese to reduce segmentation errors, repeated cross-validation, evaluation on the natural class
distribution, aspect-level analysis with the ASAP aspect labels, and multilingual transformer models such as
XLM-RoBERTa for comparison.</p>

<h2>9. References</h2>
<ol class="refs">
<li>Bu, J., Ren, L., Zheng, S., Yang, Y., Wang, J., Zhang, F. and Wu, W. (2021). ASAP: A Chinese Review Dataset
Towards Aspect Category Sentiment Analysis and Rating Prediction. <i>Proceedings of NAACL-HLT 2021</i>,
pp. 2069-2079. Data: https://github.com/Meituan-Dianping/asap</li>
<li>Pérez-Núñez, P., Blanco, E., Bolón-Canedo, V. and Remeseiro, B. (2025). <i>TripAdvisor Restaurant Reviews</i>
(Version 2.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14622324 (CC BY 4.0)</li>
<li>Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <i>Journal of Machine Learning
Research</i>, 12, 2825-2830.</li>
<li>Sun, J. jieba: Chinese text segmentation, version 0.42.1. https://github.com/fxsjy/jieba</li>
<li>Salton, G. and Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. <i>Information
Processing and Management</i>, 24(5), 513-523.</li>
<li>Manning, C. D., Raghavan, P. and Schütze, H. (2008). <i>Introduction to Information Retrieval</i>. Cambridge
University Press (TF-IDF, cosine similarity, Naive Bayes, SVM).</li>
<li>Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45, 5-32.</li>
<li>McKinney, W. (2010). Data Structures for Statistical Computing in Python (pandas). <i>Proc. SciPy</i>; Harris,
C. R. et al. (2020). Array programming with NumPy. <i>Nature</i>, 585, 357-362.</li>
<li>Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. <i>Computing in Science &amp; Engineering</i>, 9(3).</li>
<li>The Qt Company. Qt for Python (PySide6). https://doc.qt.io/qtforpython-6/</li>
<li>Figtree typeface by Erik Kennedy; Noto Sans SC by Google (SIL Open Font License 1.1). Lucide icons (ISC
License), https://lucide.dev</li>
</ol>"""

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{E(g['project_title'])}</title>
<style>
@font-face {{ font-family: Figtree; src: url('../app/assets/fonts/Figtree-Regular.ttf'); font-weight: 400; }}
@font-face {{ font-family: Figtree; src: url('../app/assets/fonts/Figtree-Medium.ttf'); font-weight: 500; }}
@font-face {{ font-family: Figtree; src: url('../app/assets/fonts/Figtree-SemiBold.ttf'); font-weight: 600; }}
@font-face {{ font-family: Figtree; src: url('../app/assets/fonts/Figtree-Bold.ttf'); font-weight: 700; }}
@font-face {{ font-family: 'Noto Sans SC'; src: url('../app/assets/fonts/NotoSansSC-Regular.ttf'); font-weight: 400; }}
@font-face {{ font-family: 'Noto Sans SC'; src: url('../app/assets/fonts/NotoSansSC-SemiBold.ttf'); font-weight: 600; }}
@page {{ size: A4; margin: 18mm 17mm 18mm 17mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: Figtree, 'Noto Sans SC', sans-serif; color: #14162B; font-size: 10.5pt; line-height: 1.5; margin: 0; }}
h1 {{ font-size: 30pt; line-height: 1.08; letter-spacing: -0.02em; margin: 0 0 8pt; }}
h2 {{ font-size: 17pt; letter-spacing: -0.01em; margin: 26pt 0 8pt; padding-top: 6pt; border-top: 2px solid #2433D6; break-after: avoid; }}
h3 {{ font-size: 12pt; margin: 16pt 0 5pt; break-after: avoid; }}
p {{ margin: 0 0 7pt; }}
a {{ color: #2433D6; text-decoration: none; word-break: break-all; }}
code {{ font-family: 'JetBrains Mono', Consolas, 'DejaVu Sans Mono', monospace; font-size: 8.8pt; background: #F4F5FA; padding: 0 3px; border-radius: 3px; }}
table {{ width: 100%; border-collapse: collapse; margin: 6pt 0 10pt; font-size: 9pt; break-inside: auto; }}
th {{ text-align: left; color: #5A5F78; font-weight: 600; border-bottom: 1.2px solid #14162B; padding: 4pt 6pt; vertical-align: bottom; }}
td {{ border-bottom: 1px solid #E4E6EF; padding: 4pt 6pt; vertical-align: top; }}
tr {{ break-inside: avoid; }}
table.narrow {{ width: auto; min-width: 60%; }}
table.samples td:last-child, table.sim td:last-child {{ font-size: 8.6pt; }}
table.models td:first-child {{ white-space: nowrap; }}
figure {{ margin: 8pt 0 12pt; break-inside: avoid; text-align: center; }}
figure img {{ max-width: 100%; }}
figure img[src*='screenshots'] {{ border: 1px solid #E4E6EF; border-radius: 4px; }}
figcaption {{ font-size: 8.8pt; color: #5A5F78; margin-top: 4pt; text-align: left; }}
.two {{ display: flex; gap: 14pt; }} .two figure {{ flex: 1; }}
.note {{ font-size: 8.8pt; color: #5A5F78; }}
.zh {{ font-family: 'Noto Sans SC', Figtree, sans-serif; }}
pre {{ font-family: 'JetBrains Mono', Consolas, 'DejaVu Sans Mono', 'Noto Sans SC', monospace; font-size: 7.8pt; line-height: 1.4;
       background: #F4F5FA; border-left: 3px solid #2433D6; padding: 7pt 9pt; white-space: pre-wrap; break-inside: avoid; margin: 0 0 10pt; font-variant-ligatures: none; }}
pre.tree {{ border-left-color: #C5C9DA; }}
.excerpt {{ break-inside: avoid; }}
.code-title {{ font-weight: 600; margin: 10pt 0 3pt; }} .code-title span {{ font-weight: 400; color: #5A5F78; }}
.err {{ border-left: 3px solid #E0533D; padding: 2pt 0 2pt 10pt; margin: 0 0 10pt; break-inside: avoid; }}
.quote {{ color: #5A5F78; font-size: 9.2pt; }}
ol.refs li {{ margin-bottom: 4pt; font-size: 9.5pt; }}
.cover {{ height: 255mm; position: relative; break-after: page; padding-top: 70mm; }}
.cover .band {{ position: absolute; top: 0; left: 0; width: 100%; height: 52mm; background: #2433D6; }}
.cover .course {{ color: #2433D6; font-weight: 600; font-size: 12pt; margin-bottom: 10pt; }}
.cover .sub {{ font-size: 15pt; color: #5A5F78; margin-bottom: 30pt; }}
.cover-table {{ width: 70%; font-size: 10.5pt; }} .cover-table th {{ border: none; border-bottom: 1px solid #E4E6EF; width: 36%; color: #5A5F78; vertical-align: top; }}
.students {{ width: 100%; font-size: 11pt; margin-top: 24pt; }}
</style></head>
<body>
{cover}
{problem}{data_sec}{method}{results}{app_sec}{concl}
</body></html>"""


def _param_label(params):
    keys = [k for k in ("alpha", "C", "min_samples_leaf") if k in params]
    return ", ".join(f"{k}={params[k]}" for k in keys)


def main():
    d = load()
    evaluation_figures(d)
    out = HERE / "Report.html"
    out.write_text(build(d), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
