"""Train the production router with the Stage-3 choice, log it to MLflow and register it.

models/
  router_v1.joblib, router_v2.joblib, ...   immutable versions
  registry.json                             metrics of every version
  CURRENT                                   file name of the live version (rollback = edit this)
"""
from __future__ import annotations

import json
from pathlib import Path

from . import fairness as F
from .data import load_messages
from .drift import reference_stats
from .embed import load_embeddings
from .router import Router, set_current
from .stage3_bias import biased_train_mask, inverse_freq_weights
from .tracking import mlflow_run
from .utils import load_json, set_seed


def next_version(models_dir: Path) -> int:
    nums = [int(p.stem.split("_v")[-1]) for p in models_dir.glob("router_v*.joblib")]
    return max(nums, default=0) + 1


def run(cfg: dict, promote: bool = True) -> str:
    seed = cfg["seed"]
    set_seed(seed)
    models_dir = Path(cfg["paths"]["models"])
    choice_p = Path(cfg["paths"]["results"], "stage3_choice.json")
    choice = load_json(choice_p) if choice_p.exists() else {"alpha": 0.0, "reweighing": False}
    df = load_messages(cfg)
    X = load_embeddings(cfg, "multilingual")
    tr = biased_train_mask(df, cfg["stage3"]["train_lang_share"], seed)
    w = inverse_freq_weights(df.lang[tr].to_numpy()) if choice["reweighing"] else None
    v = next_version(models_dir)
    router = Router.fit(X[tr], df.topic[tr].to_numpy(), df.lang[tr].to_numpy(), alpha=choice["alpha"],
                        sample_weight=w, encoder_name=cfg["embeddings"]["multilingual"], version=f"v{v}", seed=seed)
    te = (df.split == "test").to_numpy()
    y, g = df.topic[te].to_numpy(), df.lang[te].to_numpy()
    p = router.predict(X[te])
    metrics = {"accuracy": float((p == y).mean()), "accuracy_gap": F.accuracy_gap(y, p, g),
               "worst_language_accuracy": F.worst_group_accuracy(y, p, g),
               "equal_opportunity_gap": F.equal_opportunity_gap(y, p, g),
               **{f"acc_{k}": val for k, val in F.group_accuracy(y, p, g).items()}}
    router.reference = reference_stats(router, X[te], seed)   # used by monitoring
    fname = f"router_v{v}.joblib"
    router.save(models_dir / fname)

    params = {"version": f"v{v}", "alpha": choice["alpha"], "reweighing": choice["reweighing"],
              "encoder": cfg["embeddings"]["multilingual"], "n_train": int(tr.sum()),
              "train_lang_share": json.dumps(cfg["stage3"]["train_lang_share"])}
    with mlflow_run(cfg, f"router_v{v}") as ml:
        ml.log_params(params); ml.log_metrics(metrics); ml.log_artifact(str(models_dir / fname))

    reg_p = models_dir / "registry.json"
    reg = json.loads(reg_p.read_text()) if reg_p.exists() else {}
    reg[fname] = {"params": params, "metrics": metrics}
    reg_p.write_text(json.dumps(reg, indent=2))
    if promote:
        set_current(models_dir, fname)
    print(f"[router] saved {fname} (promoted={promote}) acc={metrics['accuracy']:.3f} gap={metrics['accuracy_gap']:.3f}")
    return fname
