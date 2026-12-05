"""Chart drawing shared by the analysis scripts (PNG figures) and the dashboard.

One palette is used everywhere: an ultramarine lead colour, a vermilion used
only for negative sentiment and errors, and blue-leaning greys.
"""
import matplotlib
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from src.config import FONTS_DIR, LABELS, LANGUAGES

PALETTE = {
    "ink": "#14162B",
    "muted": "#5A5F78",
    "rule": "#E4E6EF",
    "faint": "#F4F5FA",
    "surface": "#FFFFFF",
    "lead": "#2433D6",
    "lead_soft": "#8E98F2",
    "lead_wash": "#E9EBFC",
    "alert": "#E0533D",
    "quiet": "#C5C9DA",
}
SENTIMENT_COLORS = {"Negative": PALETTE["alert"], "Neutral": "#A3A8BD", "Positive": PALETTE["lead"]}
LANGUAGE_COLORS = {"es": PALETTE["lead"], "zh": PALETTE["lead_soft"]}
CM_CMAP = LinearSegmentedColormap.from_list("lead", ["#FFFFFF", "#C9CEF8", PALETTE["lead"], "#141C7A"])

_fonts_ready = False


def setup_fonts():
    """Register the bundled fonts so charts render offline with Latin and Chinese text."""
    global _fonts_ready
    if _fonts_ready:
        return
    for path in FONTS_DIR.glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))
    matplotlib.rcParams.update({
        "font.family": ["Figtree", "Noto Sans SC"],
        "font.size": 10,
        "axes.edgecolor": PALETTE["rule"],
        "axes.labelcolor": PALETTE["muted"],
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlecolor": PALETTE["ink"],
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "xtick.labelcolor": PALETTE["muted"],
        "ytick.labelcolor": PALETTE["ink"],
        "text.color": PALETTE["ink"],
        "figure.facecolor": PALETTE["surface"],
        "axes.facecolor": PALETTE["surface"],
        "savefig.facecolor": PALETTE["surface"],
        "axes.unicode_minus": False,
    })
    _fonts_ready = True


def _clean_axes(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(PALETTE["rule"])
    ax.spines["bottom"].set_color(PALETTE["rule"])
    ax.tick_params(length=0, pad=6)
    if grid_axis:
        ax.grid(axis=grid_axis, color=PALETTE["rule"], linewidth=0.8)
        ax.set_axisbelow(True)


def hbars(ax, labels, values, color=None, highlight=None, fmt="{:,.0f}", title=None, xlabel=None):
    """Horizontal bars, largest at the top, value printed at the bar end."""
    labels, values = list(labels)[::-1], list(values)[::-1]
    colors = []
    for lab in labels:
        if highlight is not None:
            colors.append(PALETTE["lead"] if lab == highlight else PALETTE["quiet"])
        else:
            colors.append(color or PALETTE["lead"])
    bars = ax.barh(range(len(labels)), values, color=colors, height=0.62)
    ax.set_yticks(range(len(labels)), labels)
    top = max(values) if values else 1
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + top * 0.015, bar.get_y() + bar.get_height() / 2, fmt.format(val),
                va="center", ha="left", fontsize=9, color=PALETTE["ink"])
    ax.set_xlim(0, top * 1.15)
    _clean_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)


def sentiment_share(ax, counts, title=None):
    """100% stacked horizontal bar per language. counts: {lang: {label: n}}."""
    langs = [lang for lang in LANGUAGES if lang in counts][::-1]
    for i, lang in enumerate(langs):
        total = sum(counts[lang].values())
        left = 0.0
        for label in LABELS:
            n = counts[lang].get(label, 0)
            share = n / total if total else 0
            ax.barh(i, share, left=left, color=SENTIMENT_COLORS[label], height=0.56,
                    edgecolor=PALETTE["surface"], linewidth=2)
            if share > 0.07:
                ax.text(left + share / 2, i, f"{share:.0%}\n{n:,}", ha="center", va="center",
                        fontsize=9, color="white" if label != "Neutral" else PALETTE["ink"])
            left += share
    ax.set_yticks(range(len(langs)), [LANGUAGES[lang] for lang in langs])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _clean_axes(ax, None)
    ax.spines["left"].set_visible(False)
    handles = [matplotlib.patches.Patch(color=SENTIMENT_COLORS[lab], label=lab) for lab in LABELS]
    ax.legend(handles=handles, ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
              fontsize=9, handlelength=1, handleheight=1)
    if title:
        ax.set_title(title, pad=34)


def length_hist(ax, values, color, title=None, xlabel="Tokens per record", bins=40):
    import numpy as np
    values = np.asarray(values)
    upper = np.percentile(values, 99) if len(values) else 1
    ax.hist(values[values <= upper], bins=bins, color=color, edgecolor=PALETTE["surface"], linewidth=0.6)
    med = float(np.median(values)) if len(values) else 0
    ax.axvline(med, color=PALETTE["ink"], linewidth=1, linestyle=(0, (3, 3)))
    ax.text(med, ax.get_ylim()[1] * 0.95, f"  median {med:.0f}", fontsize=9, va="top", color=PALETTE["ink"])
    _clean_axes(ax, "y")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Records")
    if title:
        ax.set_title(title)


def length_box(ax, data_by_lang, title=None, ylabel="Tokens per record"):
    langs = [lang for lang in LANGUAGES if lang in data_by_lang]
    parts = ax.boxplot([data_by_lang[lang] for lang in langs], vert=True, widths=0.45, patch_artist=True,
                       showfliers=False, medianprops={"color": PALETTE["ink"], "linewidth": 1.4},
                       whiskerprops={"color": PALETTE["muted"]}, capprops={"color": PALETTE["muted"]})
    for patch, lang in zip(parts["boxes"], langs):
        patch.set_facecolor(LANGUAGE_COLORS[lang])
        patch.set_edgecolor(LANGUAGE_COLORS[lang])
    ax.set_xticks(range(1, len(langs) + 1), [LANGUAGES[lang] for lang in langs])
    _clean_axes(ax, "y")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)


def grouped_by_label(ax, values, title=None, ylabel="Median tokens"):
    """values: {lang: {label: number}} drawn as grouped columns, one colour per sentiment."""
    import numpy as np
    langs = [lang for lang in LANGUAGES if lang in values]
    width = 0.26
    x = np.arange(len(langs))
    for j, label in enumerate(LABELS):
        vals = [values[lang].get(label, 0) for lang in langs]
        bars = ax.bar(x + (j - 1) * width, vals, width=width - 0.03, color=SENTIMENT_COLORS[label], label=label)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.0f}", ha="center",
                    va="bottom", fontsize=8.5, color=PALETTE["ink"])
    ax.set_xticks(x, [LANGUAGES[lang] for lang in langs])
    _clean_axes(ax, "y")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0),
              handlelength=1, handleheight=1)
    if title:
        ax.set_title(title, pad=30)


def confusion(ax, matrix, title=None, labels=LABELS):
    import numpy as np
    m = np.asarray(matrix, dtype=float)
    row = m.sum(axis=1, keepdims=True)
    share = np.divide(m, row, out=np.zeros_like(m), where=row > 0)
    ax.imshow(share, cmap=CM_CMAP, vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            dark = share[i, j] > 0.45
            ax.text(j, i, f"{int(m[i, j]):,}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9.5,
                    color="white" if dark else PALETTE["ink"],
                    fontweight="semibold" if i == j else "normal")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)


def model_scores(ax, models, scores, best, title=None, xlabel="Macro F1 on the test set"):
    hbars(ax, models, scores, highlight=best, fmt="{:.3f}", title=title, xlabel=xlabel)
    ax.set_xlim(0, 1.0)


def dumbbell(ax, models, left, right, left_label, right_label, title=None, xlabel="Macro F1"):
    """Two scores per model joined by a line (e.g. Spanish vs Chinese)."""
    ys = list(range(len(models)))[::-1]
    for y, a, b in zip(ys, left, right):
        ax.plot([a, b], [y, y], color=PALETTE["quiet"], linewidth=2.2, zorder=1)
    ax.scatter(left, ys, s=70, color=LANGUAGE_COLORS["es"], zorder=2, label=left_label,
               edgecolor=PALETTE["surface"], linewidth=1.5)
    ax.scatter(right, ys, s=70, color=LANGUAGE_COLORS["zh"], zorder=2, label=right_label,
               edgecolor=PALETTE["surface"], linewidth=1.5)
    ax.set_yticks(ys, models)
    lo = min(min(left), min(right))
    hi = max(max(left), max(right))
    pad = max((hi - lo) * 0.25, 0.02)
    ax.set_xlim(lo - pad, hi + pad)
    _clean_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0),
              handletextpad=0.3)
    if title:
        ax.set_title(title, pad=30)


def metric_grid(ax, models, metrics, values, best, title=None):
    """Small table-like dot grid: rows = models, columns = metrics."""
    import numpy as np
    vals = np.asarray(values)
    for i, model in enumerate(models):
        y = len(models) - 1 - i
        for j, _ in enumerate(metrics):
            colour = PALETTE["lead"] if model == best else PALETTE["muted"]
            ax.text(j, y, f"{vals[i, j]:.3f}", ha="center", va="center", fontsize=10,
                    color=colour, fontweight="semibold" if model == best else "normal")
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_yticks(range(len(models)), models[::-1])
    ax.set_xlim(-0.5, len(metrics) - 0.5)
    ax.set_ylim(-0.5, len(models) - 0.5)
    ax.xaxis.tick_top()
    _clean_axes(ax, None)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)
