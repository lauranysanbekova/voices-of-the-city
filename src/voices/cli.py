"""Command line entry point.

    python -m voices.cli all     --config configs/config.yaml
    python -m voices.cli stage1  --config configs/config.yaml
    python -m voices.cli rollback --to router_v1.joblib
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

from .utils import load_config

STEPS = ["data", "embed", "stage1", "stage2", "stage3", "router", "drift"]


def run_step(step: str, cfg: dict) -> None:
    from .tracking import log_stage

    if step == "data":
        from .data import build_dataset
        build_dataset(cfg)
    elif step == "embed":
        from .embed import embed_all
        embed_all(cfg)
    elif step == "stage1":
        from .stage1_clustering import run
        log_stage(cfg, "s1_clustering", run(cfg))
    elif step == "stage2":
        from .stage2_generative import run
        log_stage(cfg, "s2_generative", run(cfg))
    elif step == "stage3":
        from .stage3_bias import run
        log_stage(cfg, "s3_bias", run(cfg))
    elif step == "router":
        from .train_router import run
        run(cfg)
    elif step == "drift":
        from .drift import run
        log_stage(cfg, "s4_drift", run(cfg))


def main(argv=None) -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*n_jobs value.*")
    ap = argparse.ArgumentParser(prog="voices")
    ap.add_argument("step", choices=STEPS + ["all", "rollback", "models"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--to", help="model file name for rollback, e.g. router_v1.joblib")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    models_dir = Path(cfg["paths"]["models"])
    if a.step == "rollback":
        from .router import set_current
        if not a.to:
            raise SystemExit("--to is required, see `python -m voices.cli models`")
        set_current(models_dir, a.to)
        print(f"CURRENT -> {a.to}. Restart the API container to load it.")
    elif a.step == "models":
        reg = models_dir / "registry.json"
        cur = (models_dir / "CURRENT").read_text().strip() if (models_dir / "CURRENT").exists() else None
        for name, info in (json.loads(reg.read_text()) if reg.exists() else {}).items():
            m = info["metrics"]
            print(f"{'*' if name == cur else ' '} {name}: acc={m['accuracy']:.3f} gap={m['accuracy_gap']:.3f} "
                  f"worst={m['worst_language_accuracy']:.3f}")
    else:
        for step in (STEPS if a.step == "all" else [a.step]):
            print(f"===== {step} =====")
            run_step(step, cfg)


if __name__ == "__main__":
    main()
