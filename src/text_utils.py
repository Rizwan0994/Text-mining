"""Text normalisation, cleaning and tokenisation for Spanish and Chinese.

The same functions are used by the training pipeline and by the dashboard,
so text typed into the app is processed exactly like the training data.
"""
import html
import logging
import re
import unicodedata

import jieba

jieba.setLogLevel(logging.WARNING)

# Patterns use ASCII classes only: Chinese has no spaces, so "\S+" would
# swallow the rest of a review after a link or a "#topic#" tag.
URL_RE = re.compile(r"(https?://[\w./?=&%~:#+-]+|www\.[\w./?=&%~:#+-]+"
                    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", re.IGNORECASE | re.ASCII)
MENTION_RE = re.compile(r"@[A-Za-z0-9_.]+")
ESCAPED_WS_RE = re.compile(r"\\+[nrt]")          # literal "\n" sequences found in ASAP
DIGIT_RE = re.compile(r"\d+")
SPACE_RE = re.compile(r"\s+")
HAN_RE = re.compile(r"[一-鿿]")
LATIN_RE = re.compile(r"[a-zA-Z]")
ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍‎‏﻿"), None)

LATIN_WORD_RE = re.compile(r"[a-zñü]+")
SPANISH_ACCENTS = str.maketrans("áéíóúàèìòùâêîôûäëïö", "aeiouaeiouaeiouaeio")

# Function words (plus a few very frequent restaurant words for Chinese such as
# 店 "shop" and 吃 "eat" that appear in almost every review). Negations are
# deliberately kept out of these lists because they flip sentiment:
# Spanish "no", "ni", "nunca", "sin", "tampoco", "nada", "ningun(o/a)";
# Chinese 不、没、没有、别、无、未、非 ("bueno" vs "no bueno", "好" vs "不好").
SPANISH_STOPWORDS = set("""
de la que el en y a los se del las un por con una su para es al lo como mas pero
sus le ya o este fue ha me si mi porque esta entre cuando muy ser son tambien
hasta hay donde quien desde todo nos durante todos uno les e esto ante unos otro
otras otra el ella ellos ellas nosotros vosotros os mis tu te ti tus algo algunos
estos estas esos esas eso ese esa aqui alli alla estar estaba estan estamos fueron
era eran ser sido han he hemos habia tiene tienen tenia tener hace hacer hizo
cual cuales sobre tras cada vez veces asi bien u etc pues luego entonces mientras
""".split())

CHINESE_STOPWORDS = set("""
的 了 着 地 得 是 在 和 与 及 或 而 也 就 都 又 被 把 给 让 从 到 对 于 等 之 其
啊 吧 呢 吗 哦 呀 嘛 啦 哈 嗯 噢 么 我 我们 你 你们 他 她 它 他们 她们 这 那 这个
那个 这里 那里 这样 那样 一个 一些 个 自己 什么 因为 所以 然后 如果 虽然 可以
还是 已经 时候 有 去 来 说 次 家 店 里 上 下 吃 点 人 再 会 能 啊啊 哈哈 哈哈哈
""".split())

# Words used to spot English reviews that were filed under Spanish.
ENGLISH_MARKERS = set("the and was were very with this that for food good great place we".split())
SPANISH_MARKERS = set("el la los las que muy con para comida bueno buena sitio fue".split())

LANGUAGE_NAMES = {"es": "Spanish", "zh": "Chinese (Mandarin)"}


def fix_encoding(text: str) -> str:
    """Unify encoding variants: HTML entities, full-width forms, escaped newlines."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = ESCAPED_WS_RE.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(ZERO_WIDTH)
    # drop control characters that survive normalisation
    return "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t ")


def strip_noise(text: str) -> str:
    """Remove links, mentions, digits, punctuation and symbols (incl. emoji)."""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = DIGIT_RE.sub(" ", text)
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    return SPACE_RE.sub(" ", text).strip()


def clean_text(text: str, lang: str) -> str:
    """Return the cleaned, human-readable form of a record."""
    text = fix_encoding(text).lower()
    if lang == "es":
        # Accents are written inconsistently in user reviews ("también" /
        # "tambien"), so they are removed; "ñ" is a separate letter and is kept.
        text = text.translate(SPANISH_ACCENTS)
    return strip_noise(text)


def tokenize(clean: str, lang: str) -> list[str]:
    """Tokenise cleaned text and remove function words.

    Spanish is written with spaces between words, so a regular-expression
    word tokeniser is used. Chinese has no spaces, so the jieba segmenter is used.
    """
    if lang == "zh":
        tokens = [t.strip() for t in jieba.lcut(clean)]
        tokens = [t for t in tokens if t and (HAN_RE.search(t) or LATIN_RE.search(t))]
        return [t for t in tokens if t not in CHINESE_STOPWORDS]
    tokens = LATIN_WORD_RE.findall(clean)
    return [t for t in tokens if len(t) > 1 and t not in SPANISH_STOPWORDS]


def detect_language(text: str) -> str | None:
    """Very small script-based language identifier for the two project languages."""
    han = len(HAN_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    if han == 0 and latin == 0:
        return None
    return "zh" if han * 2 >= latin else "es"


def looks_english(clean: str) -> bool:
    """True when a Spanish-labelled review is clearly written in English."""
    words = clean.split()
    english = sum(w in ENGLISH_MARKERS for w in words)
    spanish = sum(w in SPANISH_MARKERS for w in words)
    return english >= 3 and english > 2 * spanish


def script_ratio(text: str, lang: str) -> float:
    """Share of letters that belong to the expected script (used to find irrelevant rows)."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    if lang == "zh":
        return sum(1 for ch in letters if HAN_RE.match(ch)) / len(letters)
    return sum(1 for ch in letters if ch in "abcdefghijklmnopqrstuvwxyzñü") / len(letters)


def prepare(text: str, lang: str) -> tuple[str, str]:
    """Clean + tokenise; returns (clean_text, space-joined tokens for TF-IDF)."""
    clean = clean_text(text, lang)
    return clean, " ".join(tokenize(clean, lang))
