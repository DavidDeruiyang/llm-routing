"""Select prompt-length routing thresholds on the validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import ROOT, evaluate_routes, load_requests, save_summary, select_threshold


def threshold_sweep(requests, cheap, strong, tolerance):
    lengths = requests["prompt"].str.split().str.len()
    if lengths.isna().any() or lengths.eq(0).any():
        raise ValueError("Expected a nonempty text prompt for each request.")

    # Equal lengths must route together. Only these cutoffs change a validation decision.
    rows = []
    for cutoff in [0, *sorted(lengths.unique())]:
        decisions = pd.Series(np.where(lengths <= cutoff, cheap, strong), index=requests.index)
        metrics = evaluate_routes(requests, decisions, strong)
        rows.append({"cheap_model": cheap, "strong_model": strong, "max_cheap_words": int(cutoff),
                     **metrics})
    curve = pd.DataFrame(rows)
    return select_threshold(curve, requests[f"{strong}_correct"], tolerance, "max_cheap_words")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    requests = load_requests(config, "validation", include_prompt=True)
    strong = config["strong_model"]
    curves = [threshold_sweep(requests, cheap, strong, config["accuracy_tolerance"])
              for cheap in config["models"] if cheap != strong]
    summary = pd.concat(curves, ignore_index=True)
    save_summary(summary, ROOT / "results" / "length_thresholds_validation.csv")
    print(summary.loc[summary["selected"]].to_string(index=False))


if __name__ == "__main__":
    main()
