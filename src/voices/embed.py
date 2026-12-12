"""Sentence embeddings.

* multilingual  - paraphrase-multilingual-MiniLM-L12-v2: trained so that translations
                  land close together (cross-lingual alignment).
* monolingual   - all-MiniLM-L6-v2: English-only baseline. Non-English text is split
                  into sub-word pieces it never learned, so language dominates.
* hash / hash-word - offline hashing encoders used only in tests and CI.

Embeddings are L2-normalised and cached as data/processed/emb_<name>.npy
(row order = messages.csv).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

HASH_DIM = 384


class HashEncoder:
    """Deterministic, dependency-light encoder (char or word n-gram hashing)."""

    def __init__(self, analyzer: str = "char_wb"):
        from sklearn.feature_extraction.text import HashingVectorizer

        ngram = (2, 4) if analyzer == "char_wb" else (1, 2)
        self.name = "hash" if analyzer == "char_wb" else "hash-word"
        self.vec = HashingVectorizer(n_features=HASH_DIM, analyzer=analyzer, ngram_range=ngram,
                                     alternate_sign=False, norm="l2")

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        return self.vec.transform(list(texts)).toarray().astype(np.float32)


class STEncoder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 1000, convert_to_numpy=True).astype(np.float32)


@lru_cache(maxsize=4)
def get_encoder(name: str):
    if name == "hash":
        return HashEncoder("char_wb")
    if name == "hash-word":
        return HashEncoder("word")
    return STEncoder(name)


def embed_all(cfg: dict) -> None:
    from .data import load_messages

    df = load_messages(cfg)
    for key in ("multilingual", "monolingual"):
        enc = get_encoder(cfg["embeddings"][key])
        X = enc.encode(df["text"].tolist(), batch_size=cfg["embeddings"]["batch_size"])
        out = Path(cfg["paths"]["data"], f"emb_{key}.npy")
        np.save(out, X)
        print(f"[embed] {key}: {X.shape} -> {out}")


def load_embeddings(cfg: dict, key: str = "multilingual") -> np.ndarray:
    return np.load(Path(cfg["paths"]["data"], f"emb_{key}.npy"))
