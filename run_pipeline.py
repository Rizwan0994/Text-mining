"""Runs the full analysis pipeline in order.

    python run_pipeline.py            # all steps
    python run_pipeline.py --from 2   # skip data collection
"""
import argparse
import time

from src import clean_data, collect_data, eda, tfidf_similarity, train_models

STEPS = [
    ("1. Collect raw data", collect_data.main),
    ("2. Clean and split", clean_data.main),
    ("3. Exploratory analysis", eda.main),
    ("4. TF-IDF and model training", train_models.main),
    ("5. TF-IDF terms and cosine similarity", tfidf_similarity.main),
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", type=int, default=1, help="first step to run (1-5)")
    args = parser.parse_args()
    for i, (title, step) in enumerate(STEPS, start=1):
        if i < args.start:
            continue
        print(f"\n=== {title} ===")
        t = time.time()
        step()
        print(f"({time.time() - t:.0f}s)")
