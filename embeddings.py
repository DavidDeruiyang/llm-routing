"""Frozen all-MiniLM-L6-v2 prompt representations for the routing experiment."""

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from evaluate import ROOT


ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 256
DIMENSION = 384
WEIGHT_SHA = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


def model_directory():
    folder = ROOT / "data" / "models" / "all-MiniLM-L6-v2" / REVISION
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.txt", "model.safetensors"):
        path = folder / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                staged = Path(tmp) / name
                url = f"https://huggingface.co/{ENCODER}/resolve/{REVISION}/{name}"
                with urllib.request.urlopen(url, timeout=120) as source, staged.open("wb") as target:
                    shutil.copyfileobj(source, target)
                os.replace(staged, path)
    with (folder / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("MiniLM weights differ from the pinned revision.")
    return folder


def encode_prompts(prompts, split):
    """Return embeddings in input order. Key caches by encoder, IDs and text."""
    signature = hashlib.sha256(f"{REVISION}:{MAX_LENGTH}:mean-l2-v1".encode())
    for sample_id, text in prompts.items():
        for field in (sample_id, text):
            encoded = field.encode()
            signature.update(len(encoded).to_bytes(8, "big"))
            signature.update(encoded)
    cache = ROOT / "data" / "embeddings" / f"{split}-{signature.hexdigest()}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if not np.array_equal(saved["sample_ids"], prompts.index.to_numpy(dtype=str)):
                raise ValueError("Embedding cache ID mismatch.")
            return saved["vectors"], saved["token_counts"]

    folder = model_directory()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = AutoModel.from_pretrained(folder, use_safetensors=True, local_files_only=True).to(device).eval()
    texts = prompts.tolist()
    tokens = tokenizer(texts, truncation=False, padding=False, verbose=False, return_length=True)
    counts = np.asarray(tokens["length"], dtype=np.int32)
    del tokens
    order = np.argsort(counts, kind="stable")
    vectors = np.empty((len(texts), DIMENSION), dtype=np.float32)
    print(f"Encoding {len(texts)} {split} prompts on {device}.", flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            indices = order[start:start + 32]
            batch = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                              max_length=MAX_LENGTH, return_tensors="pt").to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            vectors[indices] = normalize(pooled, p=2, dim=1).cpu().numpy()
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid normalized embeddings.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        staged = Path(tmp) / "vectors.npz"
        np.savez(staged, sample_ids=prompts.index.to_numpy(dtype=str), vectors=vectors, token_counts=counts)
        os.replace(staged, cache)
    return vectors, counts
