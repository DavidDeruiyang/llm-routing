"""Prepare a shared MMLU cohort for two offline routing experiments."""

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parent
REVISION = "784021482c3f320c6619ed4b3bb3b41a21424fcb"
SHA256 = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"
FILENAME = "routerbench_0shot.pkl"
URL = f"https://huggingface.co/datasets/withmartian/routerbench/resolve/{REVISION}/{FILENAME}"


def verify(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected SHA-256 for {path}: {digest}")


def load_raw():
    path = ROOT / "data" / "raw" / FILENAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            download = Path(folder) / FILENAME
            with urllib.request.urlopen(URL, timeout=120) as source, download.open("wb") as target:
                shutil.copyfileobj(source, target)
            verify(download)
            os.replace(download, path)
    verify(path)
    return pd.read_pickle(path)


def prompt_text(value):
    # Each zero-shot MMLU prompt is stored as the repr of a one-element list.
    messages = ast.literal_eval(value)
    if not isinstance(messages, list) or len(messages) != 1:
        raise ValueError("Expected one zero-shot MMLU message.")
    text = messages[0]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty or invalid MMLU prompt.")
    return text.strip()


def question_group(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    # Group formatting variants and common answer-option permutations.
    normalized = normalized.split("\nprint only a single choice")[0]
    parts = re.split(r"\n\s*[a-d]\)\s*", normalized)
    parts = [" ".join(part.split()) for part in parts]
    canonical = [parts[0], *sorted(parts[1:])]
    return hashlib.sha256(json.dumps(canonical).encode()).hexdigest()


def assign_splits(frame, config):
    train = config["train_fraction"]
    validation = config["validation_fraction"]
    if not (0 < train < 1 and 0 < validation < 1 - train):
        raise ValueError("Invalid train or validation fraction.")
    first = GroupShuffleSplit(n_splits=1, train_size=train, random_state=config["seed"])
    _, rest_indices = next(first.split(frame, groups=frame["group_id"]))
    rest = frame.iloc[rest_indices]
    second = GroupShuffleSplit(n_splits=1, train_size=validation / (1 - train),
                               random_state=config["seed"] + 1)
    val_indices, test_indices = next(second.split(rest, groups=rest["group_id"]))
    frame["split"] = "train"
    frame.loc[rest.index[val_indices], "split"] = "validation"
    frame.loc[rest.index[test_indices], "split"] = "test"
    if frame.groupby("group_id")["split"].nunique().max() != 1:
        raise ValueError("A question group occurs in multiple splits.")


def prepare(raw, config):
    source = raw.loc[raw["eval_name"].str.startswith(config["task_prefix"], na=False)].copy()
    frame = source[["sample_id", "eval_name", "prompt"]].copy()
    valid = frame[["sample_id", "prompt"]].notna().all(axis=1)
    audit = {}
    for alias, model in config["models"].items():
        score = pd.to_numeric(source[model], errors="coerce")
        cost = pd.to_numeric(source[f"{model}|total_cost"], errors="coerce")
        response = source[f"{model}|model_response"]
        complete = score.isin([0, 1]) & np.isfinite(cost) & (cost >= 0) & response.notna()
        audit[alias] = int((~complete).sum())
        valid &= complete
        frame[f"{alias}_correct"] = score
        frame[f"{alias}_cost"] = cost
    frame = frame.loc[valid].sort_values("sample_id").reset_index(drop=True)
    if frame.empty or not frame["sample_id"].is_unique:
        raise ValueError("Expected a nonempty cohort with unique sample IDs.")
    for alias in config["models"]:
        frame[f"{alias}_correct"] = frame[f"{alias}_correct"].astype(int)
    frame["prompt"] = frame["prompt"].map(prompt_text)
    frame["group_id"] = frame["prompt"].map(question_group)
    assign_splits(frame, config)
    training = frame.loc[frame["split"].eq("train")]
    for alias in config["models"]:
        if alias != config["strong_model"] and training[f"{alias}_correct"].nunique() != 2:
            raise ValueError(f"Training labels for {alias} require both classes.")
    summary = {
        "source": URL, "sha256": SHA256, "config": config,
        "raw_rows": len(raw), "raw_columns": len(raw.columns),
        "task_rows": len(source), "paired_rows": len(frame),
        "excluded_rows": len(source) - len(frame), "invalid_by_model": audit,
        "subjects": frame["eval_name"].nunique(), "question_groups": frame["group_id"].nunique(),
        "split_rows": frame["split"].value_counts().to_dict(),
        "train_correct_counts": {
            alias: training[f"{alias}_correct"].value_counts().sort_index().to_dict()
            for alias in config["models"]
        }
    }
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Print raw inventory and cohort checks.")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    raw = load_raw()
    frame, summary = prepare(raw, config)
    if args.inspect:
        print("Columns:", raw.columns.tolist())
        print("Rows by evaluation:", raw["eval_name"].value_counts().to_string())
    else:
        dest = ROOT / "data" / "processed"
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as folder:
            stage = Path(folder)
            frame.to_csv(stage / "requests.csv", index=False, lineterminator="\n")
            (stage / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            for name in ("requests.csv", "audit.json"):
                os.replace(stage / name, dest / name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
