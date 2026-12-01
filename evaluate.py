"""Replay model choices against paired RouterBench outcomes."""

import argparse
import json
import os
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def evaluate_routes(requests, choices, strong_model):
    """Score one model alias per sample ID. Both inputs are indexed by sample_id."""
    if requests.empty or not requests.index.is_unique or not choices.index.is_unique:
        raise ValueError("Expected a nonempty cohort with one decision per sample ID.")
    if len(choices) != len(requests) or not requests.index.isin(choices.index).all():
        raise ValueError("Decision IDs must match the request IDs.")
    choices = choices.reindex(requests.index)
    if choices.isna().any():
        raise ValueError("Missing model choice.")

    correct_count = 0
    total_cost = 0.0
    for model in choices.unique():
        selected = requests.loc[choices.eq(model)]
        scores = selected[f"{model}_correct"]
        costs = selected[f"{model}_cost"]
        if not scores.isin([0, 1]).all() or not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError(f"Invalid recorded score or cost for {model}.")
        correct_count += int(scores.sum())
        total_cost += float(costs.sum())

    count = len(requests)
    reference_cost = requests[f"{strong_model}_cost"].sum()
    if reference_cost <= 0:
        raise ValueError("A positive reference cost is required to estimate savings.")
    accuracy = correct_count / count
    return {
        "requests": count,
        "correct": correct_count,
        "accuracy": accuracy,
        "accuracy_delta_pp": 100 * (accuracy - requests[f"{strong_model}_correct"].mean()),
        "usd_per_1000": total_cost * 1000 / count,
        "savings_pct": 100 * (1 - total_cost / reference_cost),
        "strong_call_pct": 100 * choices.eq(strong_model).mean(),
    }


def load_requests(config, split, *, include_prompt=False):
    data_dir = ROOT / "data" / "processed"
    audit = json.loads((data_dir / "audit.json").read_text(encoding="utf-8"))
    if config["models"] != audit["config"]["models"]:
        raise ValueError("The configured model aliases differ from the prepared cohort.")

    columns = ["sample_id", "split"]
    if include_prompt:
        columns.append("prompt")
    for alias in config["models"]:
        columns.extend([f"{alias}_correct", f"{alias}_cost"])
    frame = pd.read_csv(data_dir / "requests.csv", usecols=columns, float_precision="round_trip")
    requests = frame.loc[frame["split"].eq(split)].set_index("sample_id")
    if len(requests) != audit["split_rows"][split]:
        raise ValueError("Split size differs from the data preparation audit.")
    return requests


def save_summary(summary, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staged = Path(folder) / destination.name
        summary.to_csv(staged, index=False, lineterminator="\n")
        os.replace(staged, destination)


def select_threshold(curve, strong_correct, tolerance, cutoff_column):
    """Mark the cheapest validation policy within the accuracy constraint."""
    tolerance = Decimal(str(tolerance))
    if not 0 <= tolerance <= 1:
        raise ValueError("Accuracy tolerance must be a fraction between 0 and 1.")
    minimum = int(strong_correct.sum()) - int(tolerance * len(strong_correct))
    eligible = curve.loc[curve["correct"] >= minimum]
    winner = eligible.sort_values(["usd_per_1000", "correct", cutoff_column],
                                  ascending=[True, False, True]).index[0]
    curve.insert(curve.columns.get_loc(cutoff_column) + 1, "minimum_correct", minimum)
    curve["selected"] = curve.index == winner
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    requests = load_requests(config, args.split)

    records = []
    for alias, model in config["models"].items():
        choices = pd.Series(alias, index=requests.index)
        metrics = evaluate_routes(requests, choices, config["strong_model"])
        records.append({"split": args.split, "policy": f"always_{alias}", "model": model, **metrics})

    summary = pd.DataFrame(records)
    destination = ROOT / "results" / f"fixed_baselines_{args.split}.csv"
    save_summary(summary, destination)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
