"""Shared helpers: config, seeds, bootstrap intervals, IO, plotting style."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import yaml


# ----------------------------------------------------------------- config / io
def load_config(path: str | os.PathLike = "configs/config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("data", "results", "models"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    for sub in ("figures", "tables"):
        Path(cfg["paths"]["results"], sub).mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # API image may not need torch for tests
        pass


def _to_builtin(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_to_builtin)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fig_path(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["results"], "figures", name)


def table_path(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["results"], "tables", name)


# ----------------------------------------------------------------- statistics
def mean_sd(values: Sequence[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


def bootstrap_ci(
    stat: Callable[[np.ndarray], float],
    n_items: int,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap. `stat` receives an index array (resampled with replacement)."""
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n_items))
    boots = np.array([stat(rng.integers(0, n_items, n_items)) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def fmt_ci(d: dict, digits: int = 3) -> str:
    return f"{d['value']:.{digits}f} [{d['ci_low']:.{digits}f}, {d['ci_high']:.{digits}f}]"


def fmt_ms(d: dict, digits: int = 3) -> str:
    return f"{d['mean']:.{digits}f} ± {d['sd']:.{digits}f}"


# ----------------------------------------------------------------- plotting
LANG_COLORS = {
    "en": "#2a6fdb", "ru": "#e4572e", "tr": "#17a398", "ar": "#a05195", "sw": "#f3a712",
    "de": "#6c757d", "es": "#8ac926", "fr": "#ff595e", "kk": "#1982c4",
}


def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    })
    return plt
