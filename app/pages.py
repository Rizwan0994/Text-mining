"""The five dashboard pages and their small building blocks."""
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt  # noqa: E402
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QComboBox, QFrame, QGridLayout,  # noqa: E402
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QScrollArea, QSizePolicy, QTableView, QTextBrowser,
                               QVBoxLayout,
                               QWidget)

from app.theme import C, chip_style, icon  # noqa: E402
from src import charts  # noqa: E402
from src.config import LABELS, LANGUAGES  # noqa: E402
from src.text_utils import ESCAPED_WS_RE  # noqa: E402

SHORT = {"es": "Spanish", "zh": "Chinese"}
EXAMPLES = {
    "es": "La comida estaba fría y el camarero fue muy maleducado. No volveremos.",
    "zh": "菜品很新鲜，服务员也很热情，环境不错，下次还会再来！",
}


# ---------------------------------------------------------------- helpers
def label(text, name=None, wrap=False):
    w = QLabel(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(wrap)
    w.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return w


def hrule():
    line = QFrame()
    line.setObjectName("rule")
    return line


class ChartCanvas(FigureCanvasQTAgg):
    """A matplotlib figure embedded in the page; redrawn from live data."""

    def __init__(self, height=300):
        charts.setup_fonts()
        self.figure = Figure(figsize=(6, height / 100), dpi=100, facecolor=C["surface"])
        super().__init__(self.figure)
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def draw_with(self, fn):
        self.figure.clear()
        fn(self.figure)
        try:
            self.figure.tight_layout(pad=1.2)
        except Exception:
            pass
        self.draw_idle()


class Segmented(QWidget):
    """Two or more mutually exclusive buttons (e.g. Spanish | Chinese)."""

    def __init__(self, options, on_change, current=None):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.keys = []
        for i, (key, text) in enumerate(options):
            b = QPushButton(text)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            radius = []
            if i == 0:
                radius.append("border-top-left-radius:8px;border-bottom-left-radius:8px;")
            if i == len(options) - 1:
                radius.append("border-top-right-radius:8px;border-bottom-right-radius:8px;")
            if i > 0:
                radius.append("margin-left:-1px;")
            b.setStyleSheet("".join(radius))
            self.group.addButton(b, i)
            lay.addWidget(b)
            self.keys.append(key)
        lay.addStretch(1)
        idx = self.keys.index(current) if current in self.keys else 0
        self.group.button(idx).setChecked(True)
        self.group.idClicked.connect(lambda i: on_change(self.keys[i]))

    def value(self):
        return self.keys[self.group.checkedId()]


class FrameTable(QAbstractTableModel):
    def __init__(self, df, columns, tooltips_col=None):
        super().__init__()
        self.df, self.columns, self.tooltips_col = df.reset_index(drop=True), columns, tooltips_col

    def rowCount(self, parent=QModelIndex()):
        return len(self.df)

    def columnCount(self, parent=QModelIndex()):
        return len(self.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        key = self.columns[index.column()][0]
        value = self.df.iloc[index.row()][key]
        if role == Qt.DisplayRole:
            if isinstance(value, float):
                return f"{value:.3f}" if value < 1.0001 and key != "rating" else f"{value:.0f}"
            text = " ".join(ESCAPED_WS_RE.sub(" ", str(value)).split())
            return text if len(text) < 160 else text[:157] + "…"
        if role == Qt.ToolTipRole and self.tooltips_col:
            return ESCAPED_WS_RE.sub(" ", str(self.df.iloc[index.row()][self.tooltips_col]))
        if role == Qt.ForegroundRole and key in ("label", "predicted"):
            from PySide6.QtGui import QColor
            return QColor(charts.SENTIMENT_COLORS.get(str(value), C["ink"]))
        if role == Qt.UserRole:
            return value
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.columns[section][1]
        return None


def make_table(height=None):
    view = QTableView()
    view.setAlternatingRowColors(True)
    view.setSelectionBehavior(QAbstractItemView.SelectRows)
    view.setSelectionMode(QAbstractItemView.SingleSelection)
    view.verticalHeader().setVisible(False)
    view.setShowGrid(False)
    view.setWordWrap(False)
    view.horizontalHeader().setHighlightSections(False)
    view.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    if height:
        view.setFixedHeight(height)
    return view


class Page(QScrollArea):
    def __init__(self, title, lead):
        super().__init__()
        self.setWidgetResizable(True)
        inner = QWidget()
        inner.setObjectName("page")
        self.setWidget(inner)
        outer = QHBoxLayout(inner)
        outer.setContentsMargins(0, 0, 0, 0)
        column = QWidget()
        column.setMaximumWidth(1180)
        outer.addWidget(column)
        self.body = QVBoxLayout(column)
        self.body.setContentsMargins(44, 36, 44, 48)
        self.body.setSpacing(18)
        self.title = label(title, "pageTitle", wrap=True)
        self.lead = label(lead, "pageLead", wrap=True)
        self.body.addWidget(self.title)
        self.body.addWidget(self.lead)
        self.body.addSpacing(6)

    def section(self, title, note=None):
        self.body.addSpacing(14)
        self.body.addWidget(label(title, "sectionTitle", wrap=True))
        if note:
            self.body.addWidget(label(note, "sectionNote", wrap=True))

    def row(self, *widgets, stretch=None):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(24)
        for i, child in enumerate(widgets):
            lay.addWidget(child, (stretch or [1] * len(widgets))[i], Qt.AlignTop)
        self.body.addWidget(w)
        return w


def stat_band(items):
    """A row of large figures separated by fine rules."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 8, 0, 8)
    lay.setSpacing(0)
    for i, (number, caption) in enumerate(items):
        cell = QWidget()
        cell.setObjectName("statCellFirst" if i == 0 else "statCell")
        cell.setAttribute(Qt.WA_StyledBackground, True)
        v = QVBoxLayout(cell)
        v.setContentsMargins(0 if i == 0 else 22, 2, 12, 2)
        v.setSpacing(2)
        v.addWidget(label(number, "bigNumber"))
        v.addWidget(label(caption, "bigLabel", wrap=True))
        lay.addWidget(cell, 1)
    return w


def titled(widget, title, note=None):
    box = QWidget()
    v = QVBoxLayout(box)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(6)
    v.addWidget(label(title, "sectionTitle", wrap=True))
    if note:
        v.addWidget(label(note, "sectionNote", wrap=True))
    v.addWidget(widget)
    return box


# ---------------------------------------------------------------- 1. dataset
class DatasetPage(Page):
    def __init__(self, data):
        counts = data.counts()
        total = sum(c["records"] for c in counts.values())
        raw = sum(c["raw"] for c in counts.values())
        removed = raw - total
        super().__init__("Dataset summary",
                         f"{total:,} restaurant reviews in two languages remain after cleaning; "
                         f"{removed:,} of {raw:,} collected records were removed.")
        self.data = data
        self.body.addWidget(stat_band([
            (f"{total:,}", "Reviews after cleaning"),
            (f"{counts['es']['records']:,}", "Spanish (TripAdvisor, Gijón)"),
            (f"{counts['zh']['records']:,}", "Chinese (Dianping)"),
            (f"{removed:,}", "Removed: missing, irrelevant or duplicate"),
        ]))
        self.body.addWidget(hrule())

        share = ChartCanvas(250)
        share.draw_with(lambda fig: charts.sentiment_share(fig.add_subplot(111),
                                                           {k: v["classes"] for k, v in counts.items()}))
        removal = make_table()
        import pandas as pd
        rows = data.removal_table()
        rows.append(("Total removed", sum(r[1] for r in rows), sum(r[2] for r in rows)))
        rem_df = pd.DataFrame(rows, columns=["reason", "es", "zh"])
        removal.setModel(FrameTable(rem_df, [("reason", "Reason"), ("es", "Spanish"), ("zh", "Chinese")]))
        removal.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        removal.setColumnWidth(1, 76)
        removal.setColumnWidth(2, 76)
        removal.verticalHeader().setDefaultSectionSize(32)
        removal.setFixedHeight(44 + 32 * len(rem_df))
        removal.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        excluded = data.collection["full_release"]["es"].get("excluded_not_spanish", 0)
        self.row(titled(share, "Sentiment classes per language",
                        "Labels come from star ratings: 1-2 Negative, 3 Neutral, 4-5 Positive."),
                 titled(removal, "Records removed during cleaning",
                        f"Before sampling, {excluded:,} reviews in other languages were excluded "
                        f"from the Gijón file."), stretch=[3, 2])

        self.section("Explore the reviews", "Filter by language, sentiment or split, and search the text. "
                     "Hover a row to read the full review.")
        controls = QWidget()
        h = QHBoxLayout(controls)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        self.lang = QComboBox()
        self.lang.addItems(["All languages", "Spanish", "Chinese"])
        self.sent = QComboBox()
        self.sent.addItems(["All sentiments"] + LABELS)
        self.split = QComboBox()
        self.split.addItems(["All splits", "train", "validation", "test"])
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search review text")
        self.search.addAction(icon("search", C["muted"], 18), QLineEdit.LeadingPosition)
        for w in (self.lang, self.sent, self.split):
            w.setMinimumWidth(150)
            h.addWidget(w)
        h.addWidget(self.search, 1)
        self.body.addWidget(controls)
        self.count = label("", "muted")
        self.body.addWidget(self.count)
        self.table = make_table(420)
        self.body.addWidget(self.table)
        self.detail = label("Select a row to see the original and the cleaned text.", "muted", wrap=True)
        self.body.addWidget(self.detail)
        for w in (self.lang, self.sent, self.split):
            w.currentIndexChanged.connect(self.refresh)
        self.search.returnPressed.connect(self.refresh)
        self.search.textChanged.connect(lambda t: self.refresh() if not t else None)
        self.refresh()

    def refresh(self):
        df = self.data.df
        lang = {1: "es", 2: "zh"}.get(self.lang.currentIndex())
        if lang:
            df = df[df["language"] == lang]
        if self.sent.currentIndex() > 0:
            df = df[df["label"] == self.sent.currentText()]
        if self.split.currentIndex() > 0:
            df = df[df["split"] == self.split.currentText()]
        q = self.search.text().strip()
        if q:
            df = df[df["text"].str.contains(q, case=False, regex=False)]
        self.view_df = df.assign(lang_name=df["language"].map(SHORT))
        model = FrameTable(self.view_df, [("record_id", "Record"), ("lang_name", "Language"),
                                          ("label", "Sentiment"), ("rating", "Stars"), ("split", "Split"),
                                          ("text", "Review")], tooltips_col="text")
        self.table.setModel(model)
        hdr = self.table.horizontalHeader()
        for i, wdt in enumerate([96, 90, 96, 60, 92]):
            hdr.setSectionResizeMode(i, QHeaderView.Fixed)
            self.table.setColumnWidth(i, wdt)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        self.table.selectionModel().currentRowChanged.connect(self.show_detail)
        self.count.setText(f"{len(self.view_df):,} reviews match")

    def show_detail(self, current, _previous):
        if not current.isValid():
            return
        r = self.view_df.iloc[current.row()]
        self.detail.setText(f"<b>{r['record_id']}</b> · {SHORT[r['language']]} · {r['label']} "
                            f"({int(r['rating'])} stars)<br><br><b>Original:</b> {ESCAPED_WS_RE.sub(" ", r['text'])}<br><br>"
                            f"<b>Tokens after cleaning:</b> {r['tokens']}")
        self.detail.setTextFormat(Qt.RichText)


# ---------------------------------------------------------------- 2. text analytics
class TextPage(Page):
    def __init__(self, data):
        super().__init__("Text analytics",
                         "Word frequencies, TF-IDF terms and review length per language, plus "
                         "cosine-similarity search over the TF-IDF vectors.")
        self.data = data
        self.lang = "es"
        self.body.addWidget(Segmented([("es", "Spanish"), ("zh", "Chinese")], self.set_lang))

        self.sent_filter = Segmented([("", "All sentiments")] + [(lab, lab) for lab in LABELS],
                                     lambda _: self.redraw())
        self.body.addWidget(self.sent_filter)
        self.freq = ChartCanvas(520)
        self.tfidf = ChartCanvas(520)
        self.freq_box = titled(self.freq, "Most frequent words", "Counts of tokens after stop-word removal.")
        self.tfidf_box = titled(self.tfidf, "Top TF-IDF terms",
                                "Mean TF-IDF weight over training reviews (unigrams and bigrams).")
        self.row(self.freq_box, self.tfidf_box)

        self.hist = ChartCanvas(300)
        self.by_label = ChartCanvas(300)
        self.row(titled(self.hist, "Review length", "Tokens per review; dashed line is the median."),
                 titled(self.by_label, "Median length by sentiment", "Both languages, tokens per review."))

        self.section("Document similarity",
                     "Type or paste a review. It is cleaned and vectorised like the training data, then "
                     "compared with every review of the same language by cosine similarity.")
        self.query = QPlainTextEdit()
        self.query.setFixedHeight(84)
        btn = QPushButton("  Find similar reviews")
        btn.setObjectName("primary")
        btn.setIcon(icon("git-compare-arrows", "#FFFFFF", 18))
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(self.run_similarity)
        bar = QWidget()
        hb = QHBoxLayout(bar)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.addWidget(btn)
        hb.addStretch(1)
        self.body.addWidget(self.query)
        self.body.addWidget(bar)
        self.sim_note = label("", "muted", wrap=True)
        self.body.addWidget(self.sim_note)
        self.sim_table = make_table(46 + 5 * 34)
        self.sim_table.verticalHeader().setDefaultSectionSize(34)
        self.sim_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body.addWidget(self.sim_table)
        cross = data.cross_language_similarity()
        self.body.addWidget(label(
            f"Across languages the mean cosine similarity between a Spanish and a Chinese review is "
            f"{cross:.6f}: the two vocabularies share no tokens, so the joint TF-IDF space behaves like two "
            f"separate blocks and each review is only ever close to reviews in its own language.",
            "muted", wrap=True))
        self.redraw()
        sample = data.df[(data.df["split"] == "test") & (data.df["language"] == "es")
                         & data.df["n_tokens"].between(15, 30)].iloc[0]["text"]
        self.query.setPlainText(sample)
        self.run_similarity()

    def set_lang(self, lang):
        self.lang = lang
        self.redraw()

    def redraw(self):
        lang, lab = self.lang, self.sent_filter.value() or None
        color = charts.LANGUAGE_COLORS[lang]
        freq = self.data.word_frequencies(lang, 20, lab)
        terms = self.data.top_tfidf(lang, 20, lab)
        self.freq.draw_with(lambda f: charts.hbars(f.add_subplot(111), [w for w, _ in freq],
                                                   [c for _, c in freq], color=color))
        self.tfidf.draw_with(lambda f: charts.hbars(f.add_subplot(111), [w for w, _ in terms],
                                                    [s for _, s in terms], color=color, fmt="{:.4f}"))
        self.hist.draw_with(lambda f: charts.length_hist(f.add_subplot(111), self.data.lengths(lang), color))
        self.by_label.draw_with(lambda f: charts.grouped_by_label(f.add_subplot(111),
                                                                  self.data.median_length_by_label()))

    def run_similarity(self):
        text = self.query.toPlainText().strip()
        if not text:
            self.sim_note.setText("Enter some text first.")
            return
        lang, rows = self.data.similar(text)
        if lang is None:
            self.sim_note.setText("No Spanish or Chinese text found. Use Latin or Chinese characters.")
            return
        if not rows:
            self.sim_note.setText("None of the words are in the TF-IDF vocabulary, so no similarity can be computed.")
            return
        import pandas as pd
        df = pd.DataFrame(rows)
        self.sim_note.setText(f"Detected language: {LANGUAGES[lang]}. Five most similar reviews:")
        self.sim_table.setModel(FrameTable(df, [("similarity", "Cosine"), ("label", "Sentiment"),
                                                ("record_id", "Record"), ("text", "Review")], tooltips_col="text"))
        hdr = self.sim_table.horizontalHeader()
        for i, wdt in enumerate([80, 96, 96]):
            hdr.setSectionResizeMode(i, QHeaderView.Fixed)
            self.sim_table.setColumnWidth(i, wdt)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)


# ---------------------------------------------------------------- 3. sentiment
class SentimentPage(Page):
    def __init__(self, data):
        super().__init__("Sentiment analytics",
                         "How sentiment is distributed in each language, and live classification of "
                         "your own text by all four trained models.")
        self.data = data
        self.section("Classify a review", "Write in Spanish or Chinese. The language is detected from the "
                     "script, the text is cleaned exactly like the training data, and each model predicts.")
        self.input = QPlainTextEdit()
        self.input.setFixedHeight(96)
        self.body.addWidget(self.input)
        bar = QWidget()
        hb = QHBoxLayout(bar)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.setSpacing(10)
        go = QPushButton("  Classify")
        go.setObjectName("primary")
        go.setIcon(icon("scan-text", "#FFFFFF", 18))
        go.setCursor(Qt.PointingHandCursor)
        go.clicked.connect(self.classify)
        hb.addWidget(go)
        for lang in ("es", "zh"):
            b = QPushButton(f"{SHORT[lang]} example")
            b.setObjectName("ghost")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, lg=lang: (self.input.setPlainText(EXAMPLES[lg]), self.classify()))
            hb.addWidget(b)
        hb.addStretch(1)
        self.body.addWidget(bar)
        self.detected = label("", "muted", wrap=True)
        self.body.addWidget(self.detected)
        self.result = QWidget()
        self.result_grid = QGridLayout(self.result)
        self.result_grid.setContentsMargins(0, 4, 0, 4)
        self.result_grid.setHorizontalSpacing(18)
        self.result_grid.setVerticalSpacing(10)
        self.body.addWidget(self.result)
        self.score_chart = ChartCanvas(230)
        self.body.addWidget(self.score_chart)

        counts = data.counts()
        self.section("Sentiment by language")
        share = ChartCanvas(250)
        share.draw_with(lambda f: charts.sentiment_share(f.add_subplot(111),
                                                         {k: v["classes"] for k, v in counts.items()}))
        neg = ChartCanvas(250)
        neg.draw_with(lambda f: charts.grouped_by_label(f.add_subplot(111), data.negation_share(),
                                                        ylabel="% of reviews"))
        self.row(titled(share, "Class balance after sampling and cleaning"),
                 titled(neg, "Reviews containing a negation word",
                        "Spanish: no, ni, nunca, sin, nada… Chinese: 不, 没, 没有, 无…"))
        ratings = ChartCanvas(260)

        def draw_ratings(fig):
            import numpy as np
            ax = fig.add_subplot(111)
            stars = [1, 2, 3, 4, 5]
            width = 0.38
            for i, lang in enumerate(("es", "zh")):
                sub = data.df[data.df["language"] == lang]["rating"].value_counts()
                vals = [int(sub.get(s, 0)) for s in stars]
                ax.bar(np.array(stars) + (i - 0.5) * width, vals, width=width - 0.04,
                       color=charts.LANGUAGE_COLORS[lang], label=SHORT[lang])
            ax.set_xticks(stars, [f"{s} star" + ("s" if s > 1 else "") for s in stars])
            charts._clean_axes(ax, "y")
            ax.set_ylabel("Reviews")
            ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
        ratings.draw_with(draw_ratings)
        self.body.addWidget(titled(ratings, "Star ratings behind the labels",
                                   "Sampling to equal class sizes over-represents 1-3 star reviews: on "
                                   "both platforms most reviews have 4-5 stars."))
        self.input.setPlainText(EXAMPLES["es"])
        self.classify()

    def classify(self):
        while self.result_grid.count():
            item = self.result_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        text = self.input.toPlainText().strip()
        if not text:
            self.detected.setText("Type a review first.")
            self.score_chart.figure.clear()
            self.score_chart.draw_idle()
            return
        lang, info, rows = self.data.predict(text)
        if lang is None:
            self.detected.setText("No Spanish or Chinese text found. The models only know these two languages.")
            return
        self.detected.setText(f"Detected language: {LANGUAGES[lang]}. Tokens used: {info['tokens'] or '(none)'}"
                              + ("" if info["known_features"] else
                                 ". None of these tokens are in the vocabulary, so predictions are guesses."))
        for c, head in enumerate(["Model", "Prediction", "Negative", "Neutral", "Positive"]):
            self.result_grid.addWidget(label(head, "muted"), 0, c)
        for r, row in enumerate(rows, start=1):
            name = row["model"] + ("  (best)" if row["model"] == self.data.best_model else "")
            self.result_grid.addWidget(label(name), r, 0)
            chip = QLabel(row["label"])
            chip.setStyleSheet(chip_style(row["label"]))
            chip.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
            self.result_grid.addWidget(chip, r, 1)
            for c, lab in enumerate(LABELS, start=2):
                self.result_grid.addWidget(label(f"{row['scores'].get(lab, 0):.0%}"), r, c)
        self.result_grid.addWidget(label("Scores are class probabilities; for Linear SVM they are a softmax of "
                                         "its decision scores.", "muted", wrap=True), len(rows) + 1, 0, 1, 5)

        def draw(fig):
            ax = fig.add_subplot(111)
            names = [r["model"] for r in rows][::-1]
            for i, r in enumerate(rows[::-1]):
                left = 0
                for lab in LABELS:
                    v = r["scores"].get(lab, 0)
                    ax.barh(i, v, left=left, color=charts.SENTIMENT_COLORS[lab], height=0.55,
                            edgecolor="white", linewidth=2)
                    left += v
            ax.set_yticks(range(len(names)), names)
            ax.set_xlim(0, 1)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            charts._clean_axes(ax, None)
            ax.spines["left"].set_visible(False)
            handles = [matplotlib.patches.Patch(color=charts.SENTIMENT_COLORS[lab], label=lab) for lab in LABELS]
            ax.legend(handles=handles, ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
                      fontsize=9, handlelength=1, handleheight=1)
        self.score_chart.draw_with(draw)


# ---------------------------------------------------------------- 4. models
METRIC_KEYS = [("accuracy", "Accuracy"), ("precision_macro", "Precision"), ("recall_macro", "Recall"),
               ("f1_macro", "Macro F1"), ("f1_weighted", "Weighted F1")]


class ModelsPage(Page):
    def __init__(self, data):
        self.data = data
        best = data.best_model
        m = data.metrics
        ranked = sorted(m, key=lambda n: m[n]["all"]["f1_macro"], reverse=True)
        top = ranked[0]
        val_f1 = data.training["models"][best]["validation_f1_macro"]
        if top == best:
            title = f"{best} is the strongest model"
            lead = (f"Chosen on the validation split (macro F1 {val_f1:.3f}); on the unseen test split it reaches "
                    f"macro F1 {m[best]['all']['f1_macro']:.3f} and accuracy {m[best]['all']['accuracy']:.3f} "
                    f"on {m[best]['all']['support']:,} reviews.")
        else:
            title = f"{best} is the selected model; the linear models are almost tied"
            lead = (f"{best} had the best validation macro F1 ({val_f1:.3f}) and was selected before the test set "
                    f"was used. On the test split it reaches {m[best]['all']['f1_macro']:.3f}, and {top} scores "
                    f"{m[top]['all']['f1_macro']:.3f}: a {m[top]['all']['f1_macro'] - m[best]['all']['f1_macro']:.3f} "
                    f"difference, well within what another random split could change.")
        super().__init__(title, lead)
        import pandas as pd
        rows = []
        for name in data.models:
            r = {"model": name + ("  (best)" if name == best else ""),
                 "val": data.training["models"][name]["validation_f1_macro"]}
            r.update({k: m[name]["all"][k] for k, _ in METRIC_KEYS})
            r.update({f"f1_{lang}": m[name][lang]["f1_macro"] for lang in LANGUAGES})
            rows.append(r)
        table = make_table(46 + 4 * 36)
        table.verticalHeader().setDefaultSectionSize(36)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        cols = [("model", "Model"), ("val", "Val. macro F1")] + METRIC_KEYS + \
               [("f1_es", "Spanish F1"), ("f1_zh", "Chinese F1")]
        table.setModel(FrameTable(pd.DataFrame(rows), cols))
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, len(cols)):
            table.setColumnWidth(i, 100)
        self.body.addWidget(titled(table, "Test-set comparison of the four models",
                                   "Precision, recall and F1 are macro averages over the three classes."))

        bars = ChartCanvas(250)
        bars.draw_with(lambda f: charts.model_scores(f.add_subplot(111), ranked,
                                                     [m[n]["all"]["f1_macro"] for n in ranked], best))
        dumb = ChartCanvas(250)
        dumb.draw_with(lambda f: charts.dumbbell(f.add_subplot(111), ranked,
                                                 [m[n]["es"]["f1_macro"] for n in ranked],
                                                 [m[n]["zh"]["f1_macro"] for n in ranked], "Spanish", "Chinese"))
        self.row(titled(bars, "Macro F1, both languages"), titled(dumb, "Macro F1 by language"))

        self.section("Confusion matrix", "Rows are the true labels, columns the predictions; each cell shows "
                     "the count and the share of its row.")
        pick = QWidget()
        hp = QHBoxLayout(pick)
        hp.setContentsMargins(0, 0, 0, 0)
        hp.setSpacing(10)
        self.model_box = QComboBox()
        self.model_box.addItems(list(data.models))
        self.model_box.setCurrentText(best)
        self.lang_box = QComboBox()
        self.lang_box.addItems(["Both languages", "Spanish", "Chinese"])
        for w in (self.model_box, self.lang_box):
            w.setMinimumWidth(200)
            hp.addWidget(w)
            w.currentIndexChanged.connect(self.redraw)
        hp.addStretch(1)
        self.body.addWidget(pick)
        self.cm = ChartCanvas(360)
        self.cm.setFixedWidth(470)
        self.per_class = label("", "body", wrap=True)
        self.per_class.setTextFormat(Qt.RichText)
        self.per_class.setAlignment(Qt.AlignTop)
        self.row(self.cm, self.per_class, stretch=[0, 1])

        self.section("Misclassified test reviews", "Reviews the selected model got wrong; hover a row for the "
                     "full text.")
        self.err_count = label("", "muted")
        self.body.addWidget(self.err_count)
        self.err_table = make_table(300)
        self.body.addWidget(self.err_table)
        self.redraw()

    def redraw(self):
        name = self.model_box.currentText()
        lang = {1: "es", 2: "zh"}.get(self.lang_box.currentIndex())
        res = self.data.metrics[name][lang or "all"]
        scope = LANGUAGES[lang] if lang else "both languages"
        self.cm.draw_with(lambda f: charts.confusion(f.add_subplot(111), res["confusion_matrix"]))
        pc = res["per_class"]
        cm = res["confusion_matrix"]
        neutral_to = {LABELS[j]: cm[1][j] for j in (0, 2)}
        worst = min(LABELS, key=lambda lab: pc[lab]["f1-score"])
        lines = [f"<b>{name}</b>, {scope}: accuracy {res['accuracy']:.3f}, macro F1 {res['f1_macro']:.3f}.<br><br>"]
        for lab in LABELS:
            lines.append(f"<b>{lab}</b>: precision {pc[lab]['precision']:.2f}, recall {pc[lab]['recall']:.2f}, "
                         f"F1 {pc[lab]['f1-score']:.2f}<br>")
        lines.append(f"<br>The weakest class is <b>{worst}</b>. Neutral reviews that were misread went to "
                     f"Negative {neutral_to['Negative']} times and to Positive {neutral_to['Positive']} times: "
                     f"3-star reviews usually mix praise and complaints, so they sit between the other two "
                     f"classes. Clear Negative and Positive reviews are rarely confused with each other "
                     f"({cm[0][2]} and {cm[2][0]} cases).")
        self.per_class.setText("".join(lines))

        errs = self.data.errors(name, lang)
        self.err_count.setText(f"{len(errs):,} of {res['support']:,} test reviews misclassified")
        errs = errs.assign(lang_name=errs["language"].map(SHORT))
        self.err_table.setModel(FrameTable(errs, [("lang_name", "Language"), ("rating", "Stars"),
                                                  ("label", "True"), ("predicted", "Predicted"),
                                                  ("text", "Review")], tooltips_col="text"))
        hdr = self.err_table.horizontalHeader()
        for i, wdt in enumerate([90, 60, 90, 96]):
            hdr.setSectionResizeMode(i, QHeaderView.Fixed)
            self.err_table.setColumnWidth(i, wdt)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)


# ---------------------------------------------------------------- 5. findings
class FindingsPage(QWidget):
    """Written interpretation; a text browser lays out long mixed Latin/Chinese text reliably."""

    def __init__(self, data, findings_html):
        super().__init__()
        self.setObjectName("page")
        self.setAttribute(Qt.WA_StyledBackground, True)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        column = QWidget()
        column.setMaximumWidth(1180)
        outer.addWidget(column)
        body = QVBoxLayout(column)
        body.setContentsMargins(44, 36, 44, 0)
        body.setSpacing(18)
        body.addWidget(label("Findings and conclusions", "pageTitle", wrap=True))
        body.addWidget(label("What the analysis shows, written from the numbers computed on this machine.",
                             "pageLead", wrap=True))
        self.text = QTextBrowser()
        self.text.setObjectName("findings")
        self.text.setOpenLinks(False)
        self.text.setFrameShape(QFrame.NoFrame)
        self.text.document().setDocumentMargin(0)
        self.text.setHtml(f"<div style='font-size:15px; line-height:150%'>{findings_html}</div>")
        self.text.setMaximumWidth(920)
        body.addWidget(self.text, 1)
