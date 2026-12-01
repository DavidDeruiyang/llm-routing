"""Evaluate validation-selected routers on held-out requests and export the comparison."""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from embeddings import ENCODER, MAX_LENGTH, REVISION, encode_prompts
from evaluate import ROOT, evaluate_routes, load_requests, save_summary

RESULTS = ROOT / "results"
METHODS = {"length": "Length", "tfidf": "TF-IDF", "minilm": "MiniLM"}
COLORS = {"length": "#64748b", "tfidf": "#0072b2", "minilm": "#b4490c"}


def frozen_policies(config):
    policies = {}
    for method in METHODS:
        sweep = pd.read_csv(RESULTS / f"{method}_thresholds_validation.csv",
                            float_precision="round_trip")
        selected = sweep.loc[sweep.selected].set_index("cheap_model", verify_integrity=True)
        bundle = None
        if method != "length":
            bundle = joblib.load(RESULTS / f"{method}_routers.joblib")
            if bundle["config"] != config:
                raise ValueError(f"{method} training configuration differs from evaluation.")
            if method == "minilm":
                encoder = bundle["encoding"]
                if (encoder["encoder"], encoder["revision"], encoder["max_tokens"]) != (ENCODER, REVISION, MAX_LENGTH):
                    raise ValueError("Encoder settings differ from training.")
        for cheap in config["models"]:
            if cheap == config["strong_model"]:
                continue
            row = selected.loc[cheap]
            if row.strong_model != config["strong_model"]:
                raise ValueError("Unexpected reference model.")
            if bundle is None:
                policies[method, cheap] = (int(row.max_cheap_words), None)
            else:
                router = bundle["routers"][cheap]
                if router["threshold"] != row.threshold:
                    raise ValueError("Saved and validation-selected thresholds differ.")
                policies[method, cheap] = (router["threshold"], router["pipeline"])
    return policies


def plot_results(summary, config, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    strong = config["strong_model"]
    for ax, cheap in zip(axes, [m for m in config["models"] if m != strong]):
        for method, label in METHODS.items():
            curve = pd.read_csv(RESULTS / f"{method}_thresholds_validation.csv")
            curve = curve[curve.cheap_model == cheap].sort_values("usd_per_1000")
            ax.plot(curve.usd_per_1000, curve.accuracy_delta_pp, color=COLORS[method],
                    lw=1.1, alpha=.7, label=label)
            point = summary[(summary.method == method) & (summary.cheap_model == cheap)].iloc[0]
            ax.scatter(point.usd_per_1000, point.accuracy_delta_pp, color=COLORS[method],
                       edgecolor="white", s=72, linewidth=1, zorder=5)
        ref = summary[summary.method == f"always_{strong}"].iloc[0]
        ax.scatter(ref.usd_per_1000, 0, marker="D", s=48, color="#202020", zorder=5)
        ax.axhline(-100 * config["accuracy_tolerance"], ls="--", lw=1, color="#222222")
        ax.set(title=f"{config['models'][cheap].split('/')[-1]} / GPT-4",
               xlabel="Estimated USD per 1,000 requests")
        ax.grid(alpha=.2)
    observed = summary[summary.method.isin(METHODS)].accuracy_delta_pp
    axes[0].set_ylim(min(-3, observed.min() - .5), max(.5, observed.max() + .3))
    axes[0].set_ylabel("Accuracy difference from GPT-4 (pp)")
    axes[0].legend(frameon=False)
    fig.suptitle("Validation threshold sweeps and frozen test results\n"
                 "Lines: validation   •   Dots: test   •   Diamond: test GPT-4   •   Dashed: accuracy floor",
                 fontsize=12)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    policies = frozen_policies(config)
    strong = config["strong_model"]
    frame = load_requests(config, "test", include_prompt=True)
    vectors, counts = encode_prompts(frame.prompt, "test")
    words = frame.prompt.str.split().str.len()
    details = frame.copy()
    details["word_count"] = words
    details["encoder_tokens"] = counts
    rows = []
    for model in config["models"]:
        fixed = pd.Series(model, index=frame.index)
        rows.append({"method": f"always_{model}", "cheap_model": "", **evaluate_routes(frame, fixed, strong)})
    for (method, cheap), (cutoff, classifier) in policies.items():
        if method == "length":
            score = words
            low = score <= cutoff
        else:
            inputs = vectors if method == "minilm" else frame.prompt
            score = classifier.predict_proba(inputs)[:, 1]
            low = score >= cutoff
        choices = pd.Series(np.where(low, cheap, strong), index=frame.index)
        metrics = evaluate_routes(frame, choices, strong)
        cheap_right = frame[f"{cheap}_correct"].eq(1)
        strong_right = frame[f"{strong}_correct"].eq(1)
        rows.append({"method": method, "cheap_model": cheap, "threshold": cutoff, **metrics,
                     "cheap_calls": int(low.sum()),
                     "lost_to_cheap": int((low & strong_right & ~cheap_right).sum()),
                     "gained_from_cheap": int((low & ~strong_right & cheap_right).sum()),
                     "upgraded_cheap_correct": int((~low & cheap_right).sum())})
        details[f"{method}_{cheap}_score"] = score
        details[f"{method}_{cheap}_choice"] = choices
    summary = pd.DataFrame(rows)
    summary["within_target"] = summary.accuracy_delta_pp >= -100 * config["accuracy_tolerance"] - 1e-10
    save_summary(summary, RESULTS / "test_summary.csv")
    save_summary(details.reset_index(), RESULTS / "test_decisions.csv")
    plot_results(summary, config, RESULTS / "cost_accuracy.png")
    print(summary.to_string(index=False))
    print("Truncated test prompts:", int((counts > MAX_LENGTH).sum()))


if __name__ == "__main__":
    main()
