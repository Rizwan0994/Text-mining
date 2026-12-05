"""Shared paths and constants for the pipeline and the dashboard."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
METRICS = OUTPUTS / "metrics"
FONTS_DIR = ROOT / "app" / "assets" / "fonts"

RAW_SPANISH = DATA_RAW / "spanish_raw.csv"
RAW_CHINESE = DATA_RAW / "chinese_raw.csv"
COLLECTION_LOG = DATA_RAW / "collection_log.json"
CLEAN_DATASET = DATA_PROCESSED / "clean_dataset.csv"
CLEANING_REPORT = DATA_PROCESSED / "cleaning_report.json"

VECTORIZER_FILE = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_FILES = {
    "Multinomial NB": MODELS_DIR / "multinomial_nb.joblib",
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "Linear SVM": MODELS_DIR / "linear_svm.joblib",
    "Random Forest": MODELS_DIR / "random_forest.joblib",
}

RANDOM_STATE = 42

LANGUAGES = {"es": "Spanish", "zh": "Chinese (Mandarin)"}
LABELS = ["Negative", "Neutral", "Positive"]

# Source definitions. Both are published research datasets of restaurant reviews.
SOURCES = {
    "es": {
        "name": "TripAdvisor Restaurant Reviews v2.0.0, Gijón (Spain) city file "
                "(Pérez-Núñez, Blanco, Bolón-Canedo & Remeseiro, 2025)",
        "repo": "https://doi.org/10.5281/zenodo.14622324",
        "files": ["https://zenodo.org/records/14622324/files/Gij%C3%B3n.zip"],
        "origin": "Restaurant reviews written by users on TripAdvisor (https://www.tripadvisor.es/)",
        "license": "Creative Commons Attribution 4.0 (CC BY 4.0)",
    },
    "zh": {
        "name": "ASAP: Chinese restaurant reviews from the Dianping app (Bu et al., NAACL 2021)",
        "repo": "https://github.com/Meituan-Dianping/asap",
        "files": [
            "https://raw.githubusercontent.com/Meituan-Dianping/asap/master/data/train.csv",
            "https://raw.githubusercontent.com/Meituan-Dianping/asap/master/data/dev.csv",
            "https://raw.githubusercontent.com/Meituan-Dianping/asap/master/data/test.csv",
        ],
        "origin": "User reviews written on Dianping (https://www.dianping.com/)",
        "license": "Apache License 2.0",
    },
}

# Both sources are large and mostly positive, so each language is sampled to
# at most this many reviews per sentiment group (1-2, 3 and 4-5 stars).
PER_CLASS = 3400
