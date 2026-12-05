"""Step 1 - Data collection.

Chinese: the ASAP release (Dianping restaurant reviews) is downloaded from
the authors' GitHub repository.
Spanish: the TripAdvisor Restaurant Reviews release is downloaded once from
Zenodo (Gijón.zip) and placed in data/external/.

No scraping of the original websites is done: the terms of use of both
TripAdvisor and Dianping forbid automated collection, so the published
research releases of the reviews are used instead. User identifiers and image
links from the TripAdvisor files are not kept; the public review page URL is kept as provenance.
"""
import hashlib
import io
import json
import pickle
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import (COLLECTION_LOG, DATA_RAW, PER_CLASS, RANDOM_STATE, RAW_CHINESE,
                        RAW_SPANISH, ROOT, SOURCES)

EXTERNAL = ROOT / "data" / "external"
SAFE_BUILTINS = {("builtins", "slice"), ("builtins", "object"), ("_codecs", "encode"),
                 ("copyreg", "_reconstructor"), ("datetime", "datetime"), ("datetime", "date")}


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "text-mining-course-project"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def star_group(star: float) -> str:
    """Rating-to-label rule used for both languages (1-5 stars)."""
    if star <= 2:
        return "Negative"
    if star == 3:
        return "Neutral"
    return "Positive"


def sample_per_class(df: pd.DataFrame, star_col: str) -> pd.DataFrame:
    group = df[star_col].apply(star_group)
    picks = []
    for name in sorted(group.unique()):
        members = df[group == name]
        picks.append(members.sample(n=min(len(members), PER_CLASS), random_state=RANDOM_STATE))
    return pd.concat(picks)


def summarise(df: pd.DataFrame, star_col: str) -> dict:
    return {
        "records": int(len(df)),
        "star_counts": {str(int(k)): int(v) for k, v in df[star_col].value_counts().sort_index().items()},
        "group_counts": {k: int(v) for k, v in df[star_col].apply(star_group).value_counts().items()},
    }


class SafeUnpickler(pickle.Unpickler):
    """Only lets the pickle build pandas/numpy objects, so it cannot run other code."""

    def find_class(self, module, name):
        if module.split(".")[0] in ("pandas", "numpy") or (module, name) in SAFE_BUILTINS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked class in pickle: {module}.{name}")


def load_pickle(payload: bytes) -> pd.DataFrame:
    return SafeUnpickler(io.BytesIO(payload)).load()


def collect_chinese(log: dict) -> pd.DataFrame:
    parts = []
    for url in SOURCES["zh"]["files"]:
        payload = download(url)
        log["files"].append({"url": url, "bytes": len(payload),
                             "sha256": hashlib.sha256(payload).hexdigest()})
        part = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig")
        part["asap_split"] = url.rsplit("/", 1)[-1].replace(".csv", "")
        parts.append(part[["id", "review", "star", "asap_split"]])
    full = pd.concat(parts, ignore_index=True)
    log["full_release"]["zh"] = summarise(full, "star")

    sampled = sample_per_class(full, "star").sort_values("id").reset_index(drop=True)
    out = pd.DataFrame({
        "record_id": [f"zh-{i:05d}" for i in range(len(sampled))],
        "language": "zh",
        "text": sampled["review"],
        "rating": sampled["star"].astype(int),
        "source_review_id": sampled["id"],
        "restaurant_id": pd.NA,
        "review_date": pd.NA,
        "source_file": "asap/data/" + sampled["asap_split"] + ".csv",
        "source_url": SOURCES["zh"]["repo"],
    })
    return out


def find_spanish_zip() -> Path:
    zips = sorted(EXTERNAL.glob("*.zip"))
    if not zips:
        sys.exit(f"Place the TripAdvisor city zip (Gijón.zip from {SOURCES['es']['repo']}) "
                 f"in {EXTERNAL} and run again.")
    return zips[0]


def collect_spanish(log: dict) -> pd.DataFrame:
    path = find_spanish_zip()
    log["files"].append({"url": SOURCES["es"]["repo"], "local_file": path.name,
                         "bytes": path.stat().st_size,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith("reviews.pkl"))
        payload = zf.read(name)
    reviews = load_pickle(payload)
    del payload
    reviews = reviews.rename(columns={"reviewId": "review_id", "itemId": "item_id"})
    file_records = len(reviews)
    language_counts = reviews["language"].value_counts()

    reviews = reviews[reviews["language"] == "es"].copy()
    reviews["stars"] = (reviews["rating"] // 10).astype(int)        # 10-50 scale -> 1-5
    reviews = reviews[reviews["stars"].between(1, 5)]
    log["full_release"]["es"] = summarise(reviews, "stars")
    log["full_release"]["es"]["city_file"] = path.name
    log["full_release"]["es"]["records_in_file_all_languages"] = int(file_records)
    log["full_release"]["es"]["excluded_not_spanish"] = int(file_records - language_counts.get("es", 0))
    log["full_release"]["es"]["date_range"] = [str(reviews["date"].min()), str(reviews["date"].max())]

    sampled = sample_per_class(reviews, "stars").sort_values("review_id").reset_index(drop=True)
    title = sampled["title"].fillna("").astype(str).str.strip()
    body = sampled["text"].fillna("").astype(str).str.strip()
    # Older reviews use the first words of the text as the title; keep it only
    # when it adds something, otherwise those words would be counted twice.
    repeats = [b.lower().startswith(t.lower().rstrip(".… ")) for t, b in zip(title, body)]
    title = title.where(~pd.Series(repeats, index=title.index), "")
    log["full_release"]["es"]["title_repeated_in_text"] = int(sum(repeats))
    out = pd.DataFrame({
        "record_id": [f"es-{i:05d}" for i in range(len(sampled))],
        "language": "es",
        "text": [f"{t}. {b}" if t else b for t, b in zip(title, body)],
        "rating": sampled["stars"],
        "source_review_id": sampled["review_id"],
        "restaurant_id": sampled["item_id"],
        "review_date": sampled["date"].astype(str),
        "source_file": path.name + "/" + name,
        "source_url": sampled["url"],
    })
    return out


def main():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    log = {"collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "method": ("Download of the published research releases (Zenodo for Spanish, "
                      "GitHub for Chinese); no direct scraping of TripAdvisor or Dianping"),
           "sources": SOURCES, "files": [], "full_release": {},
           "sampling": (f"Up to {PER_CLASS} reviews per sentiment group "
                        f"(1-2, 3 and 4-5 stars) per language, random_state={RANDOM_STATE}"),
           "fields_not_kept": "TripAdvisor userId and image links (privacy); users.pkl is not read"}

    es = collect_spanish(log)
    zh = collect_chinese(log)
    es.to_csv(RAW_SPANISH, index=False, encoding="utf-8")
    zh.to_csv(RAW_CHINESE, index=False, encoding="utf-8")

    log["raw_records"] = {"es": int(len(es)), "zh": int(len(zh))}
    COLLECTION_LOG.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Spanish raw records: {len(es)} -> {RAW_SPANISH.name}")
    print(f"Chinese raw records: {len(zh)} -> {RAW_CHINESE.name}")


if __name__ == "__main__":
    main()
