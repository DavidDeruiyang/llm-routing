"""Analyze frozen routing decisions using paired question-group resampling."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPLICATES = 10000


def intervals(frame, low, cheap, strong, seed):
    correct_diff = (frame[f"{cheap}_correct"] - frame[f"{strong}_correct"]) * low
    saved = (frame[f"{strong}_cost"] - frame[f"{cheap}_cost"]) * low
    totals = pd.DataFrame({
        "n": 1, "correct_diff": correct_diff, "saved": saved,
        "base_cost": frame[f"{strong}_cost"],
    }).groupby(frame.group_id).sum().to_numpy()
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, REPLICATES, 100):
        indices = rng.integers(len(totals), size=(min(100, REPLICATES - start), len(totals)))
        n, delta, savings, cost = totals[indices].sum(axis=1).T
        estimates.append(np.column_stack((100 * delta / n, 100 * savings / cost)))
    bounds = np.percentile(np.concatenate(estimates), [2.5, 97.5], axis=0)
    return dict(zip(("delta_pp_low", "savings_pct_low", "delta_pp_high", "savings_pct_high"),
                    bounds.ravel()))


def main():
    config = json.loads((ROOT / "config.json").read_text())
    strong = config["strong_model"]
    source = pd.read_csv(ROOT / "data/processed/requests.csv").query("split == 'test'")
    source = source.set_index("sample_id", verify_integrity=True)
    decisions = pd.read_csv(RESULTS / "test_decisions.csv").set_index("sample_id", verify_integrity=True)
    if set(decisions.index) != set(source.index):
        raise ValueError("Test decisions do not cover the held-out split.")
    frame = source.join(decisions.filter(regex="_choice$"))
    summary = pd.read_csv(RESULTS / "test_summary.csv")
    interval_rows, overlap_rows = [], []
    for cheap in config["models"]:
        if cheap == strong:
            continue
        low_calls = {}
        delta = frame[f"{cheap}_correct"] - frame[f"{strong}_correct"]
        for method in ("length", "tfidf", "minilm"):
            choices = frame[f"{method}_{cheap}_choice"]
            if not choices.isin([cheap, strong]).all():
                raise ValueError("Unknown routing decision.")
            low = choices.eq(cheap)
            low_calls[method] = low
            row = summary[(summary.method == method) & (summary.cheap_model == cheap)].iloc[0]
            if low.sum() != row.cheap_calls or not np.isclose((delta * low).mean() * 100, row.accuracy_delta_pp):
                raise ValueError("Decisions disagree with frozen evaluation.")
            interval_rows.append({
                "method": method, "cheap_model": cheap, "accuracy_delta_pp": row.accuracy_delta_pp,
                "savings_pct": row.savings_pct, **intervals(frame, low, cheap, strong, config["seed"]),
            })
        for tfidf, minilm in ((True, True), (True, False), (False, True), (False, False)):
            subset = delta[(low_calls["tfidf"] == tfidf) & (low_calls["minilm"] == minilm)]
            overlap_rows.append({
                "cheap_model": cheap, "tfidf_calls_cheap": tfidf, "minilm_calls_cheap": minilm,
                "requests": len(subset), "only_strong_correct": subset.eq(-1).sum(),
                "only_cheap_correct": subset.eq(1).sum(),
            })
    pd.DataFrame(interval_rows).to_csv(RESULTS / "test_intervals.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(RESULTS / "test_route_overlap.csv", index=False)


if __name__ == "__main__":
    main()
