"""The routing model used in Stage 3 and served by the API in Stage 4.

Router = (optional) language-mean centering  ->  logistic regression over topics.

Mitigation ("language centering"): every language occupies its own region of the
embedding space. We subtract alpha * (mean of that language - global mean), so
alpha = 0 is the plain model and alpha = 1 removes the whole language offset.
At inference the language is predicted by a small probe (no language field needed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

DISCLAIMER = ("Automatic routing suggestion only. A human operator must review low-confidence "
              "messages; routing quality differs by language (see Model Card).")


@dataclass
class Router:
    clf: LogisticRegression
    lang_probe: LogisticRegression
    lang_means: dict
    global_mean: np.ndarray
    alpha: float
    topics: list
    encoder_name: str
    version: str = "dev"
    reference: dict = field(default_factory=dict)   # statistics for drift monitoring

    # ------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, X, y_topic, langs, alpha=0.0, sample_weight=None, encoder_name="", version="dev",
            C: float = 1.0, seed: int = 0) -> "Router":
        langs = np.asarray(langs)
        gm = X.mean(0)
        means = {lg: X[langs == lg].mean(0) for lg in np.unique(langs)}
        probe = LogisticRegression(max_iter=1000, C=1.0, random_state=seed).fit(X, langs)
        r = cls(clf=None, lang_probe=probe, lang_means=means, global_mean=gm, alpha=float(alpha),
                topics=sorted(set(y_topic)), encoder_name=encoder_name, version=version)
        Xt = r.transform(X, langs)
        r.clf = LogisticRegression(max_iter=2000, C=C, random_state=seed).fit(Xt, y_topic, sample_weight=sample_weight)
        r.topics = list(r.clf.classes_)
        return r

    # ------------------------------------------------------------ inference
    def detect_language(self, X) -> np.ndarray:
        return self.lang_probe.predict(X)

    def transform(self, X, langs=None) -> np.ndarray:
        if self.alpha == 0:
            return X
        langs = self.detect_language(X) if langs is None else np.asarray(langs)
        shift = np.stack([self.lang_means.get(lg, self.global_mean) - self.global_mean for lg in langs])
        return X - self.alpha * shift

    def predict_proba(self, X, langs=None) -> np.ndarray:
        return self.clf.predict_proba(self.transform(X, langs))

    def predict(self, X, langs=None) -> np.ndarray:
        return self.clf.classes_[self.predict_proba(X, langs).argmax(1)]

    def predict_texts(self, texts, langs=None, top_k: int = 3) -> list[dict]:
        from .embed import get_encoder

        X = get_encoder(self.encoder_name).encode(list(texts))
        det = self.detect_language(X)
        langs = det if langs is None else np.array([lg or d for lg, d in zip(langs, det)])
        P = self.predict_proba(X, langs)
        out = []
        for p, lg in zip(P, langs):
            order = np.argsort(-p)[:top_k]
            out.append({"topic": str(self.clf.classes_[order[0]]), "confidence": float(p[order[0]]),
                        "top_k": [{"topic": str(self.clf.classes_[j]), "p": float(p[j])} for j in order],
                        "language": str(lg), "needs_human_review": bool(p[order[0]] < 0.5)})
        return out

    # ------------------------------------------------------------ persistence
    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "Router":
        return joblib.load(path)


# ------------------------------------------------------------ model registry (file based)
def current_model_path(models_dir) -> Path:
    """models/CURRENT holds the file name of the live model -> one-line rollback."""
    models_dir = Path(models_dir)
    pointer = models_dir / "CURRENT"
    if not pointer.exists():
        raise FileNotFoundError(f"No {pointer}. Train a router first (python -m voices.cli router).")
    return models_dir / pointer.read_text().strip()


def set_current(models_dir, filename: str) -> None:
    models_dir = Path(models_dir)
    if not (models_dir / filename).exists():
        raise FileNotFoundError(models_dir / filename)
    (models_dir / "CURRENT").write_text(filename + "\n")
