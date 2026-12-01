"""Train prompt correctness predictors and select thresholds on validation."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from evaluate import ROOT, evaluate_routes, load_requests, save_summary, select_threshold


def probability_sweep(requests, cheap, strong, probabilities, tolerance):
    # Each distinct probability changes a decision once. Include both fixed policies.
    cutoffs = [0.0, *np.unique(probabilities)[1:], np.nextafter(1.0, 2.0)]
    rows = []
    for cutoff in cutoffs:
        choices = pd.Series(np.where(probabilities >= cutoff, cheap, strong), index=requests.index)
        rows.append({"cheap_model": cheap, "strong_model": strong, "threshold": cutoff,
                     **evaluate_routes(requests, choices, strong)})
    return select_threshold(pd.DataFrame(rows), requests[f"{strong}_correct"],
                            tolerance, "threshold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--features", choices=["tfidf", "minilm"], default="tfidf")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    training = load_requests(config, "train", include_prompt=True)
    validation = load_requests(config, "validation", include_prompt=True)
    features = args.features
    train_inputs = training["prompt"]
    val_inputs = validation["prompt"]
    metadata = {}
    if features == "minilm":
        from embeddings import ENCODER, MAX_LENGTH, REVISION, encode_prompts
        train_inputs, train_lengths = encode_prompts(train_inputs, "train")
        val_inputs, val_lengths = encode_prompts(val_inputs, "validation")
        metadata = {"encoder": ENCODER, "revision": REVISION, "max_tokens": MAX_LENGTH,
                    "pooling": "attention-mask mean, L2-normalized",
                    "train_truncated": int((train_lengths > MAX_LENGTH).sum()),
                    "validation_truncated": int((val_lengths > MAX_LENGTH).sum())}
        print(metadata, flush=True)
    strong = config["strong_model"]
    curves = []
    routers = {}
    for cheap in config["models"]:
        if cheap == strong:
            continue
        classifier = LogisticRegression(solver="liblinear", C=1.0, random_state=config["seed"])
        pipeline = make_pipeline(TfidfVectorizer(min_df=2), classifier) if features == "tfidf" else classifier
        pipeline.fit(train_inputs, training[f"{cheap}_correct"])
        probabilities = pipeline.predict_proba(val_inputs)[:, 1]
        curve = probability_sweep(validation, cheap, strong, probabilities, config["accuracy_tolerance"])
        curves.append(curve)
        routers[cheap] = {"pipeline": pipeline, "threshold": float(curve.loc[curve.selected, "threshold"].item())}

    summary = pd.concat(curves, ignore_index=True)
    destination = ROOT / "results"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        staged = Path(folder) / f"{features}_routers.joblib"
        joblib.dump({"config": config, "routers": routers, "features": features,
                     "encoding": metadata}, staged, compress=3)
        os.replace(staged, destination / staged.name)
    save_summary(summary, destination / f"{features}_thresholds_validation.csv")
    print(summary.loc[summary.selected].to_string(index=False))


if __name__ == "__main__":
    main()
