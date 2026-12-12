"""Thin MLflow wrapper (local file store in ./mlruns). Experiment tracking for every stage."""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from pathlib import Path


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, bool):
            out[key] = float(v)
        elif isinstance(v, (int, float)):
            out[key] = float(v)
    return {re.sub(r"[^\w\-./ ]", "_", k)[:250]: v for k, v in out.items() if v == v}  # drop NaN


@contextmanager
def mlflow_run(cfg: dict, run_name: str):
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")   # simple local store, no DB server
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    import mlflow

    mlflow.set_tracking_uri(Path(cfg["paths"].get("mlruns", "mlruns")).resolve().as_uri())
    mlflow.set_experiment("voices-of-the-city")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("config_seed", cfg["seed"])
        mlflow.log_param("data_source", cfg["data"]["source"])
        yield mlflow


def log_stage(cfg: dict, stage: str, summary: dict) -> None:
    with mlflow_run(cfg, stage) as ml:
        ml.log_metrics(flatten(summary))
        fig_dir = Path(cfg["paths"]["results"], "figures")
        for f in sorted(fig_dir.glob(f"{stage[:2]}*.png")):
            ml.log_artifact(str(f), artifact_path="figures")
