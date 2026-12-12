"""Stage 3 - Ethics and bias: does the router serve every language equally?

Setting: the hotline has labelled history mostly in English (train_lang_share in the
config). The router must route messages in all languages.

* 3 fairness metrics with 95% paired bootstrap intervals:
  accuracy parity gap, equal-opportunity (recall) gap, worst-language accuracy
* intersectional subgroup: language x message length
* proxy: the embedding itself encodes language (probe), strongest principal component
* mitigation: language centering (alpha) +/- reweighing -> accuracy vs fairness curve
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from . import fairness as F
from .data import load_messages
from .embed import load_embeddings
from .router import Router
from .utils import bootstrap_ci, fig_path, mean_sd, plt_setup, save_json, set_seed, table_path


def biased_train_mask(df: pd.DataFrame, shares: dict, seed: int) -> np.ndarray:
    """Keep share[lang] of the training ids for each language (independent draws)."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(df), bool)
    for lg, sh in shares.items():
        rows = np.where((df.split == "train") & (df.lang == lg))[0]
        keep = rng.choice(rows, size=max(1, int(round(sh * len(rows)))), replace=False)
        mask[keep] = True
    return mask


def inverse_freq_weights(langs: np.ndarray) -> np.ndarray:
    vals, cnt = np.unique(langs, return_counts=True)
    w = {v: len(langs) / (len(vals) * c) for v, c in zip(vals, cnt)}
    return np.array([w[lg] for lg in langs])


def eta_squared(x: np.ndarray, groups: np.ndarray) -> float:
    """Share of the variance of x explained by the grouping (0..1)."""
    grand = x.mean()
    ss_b = sum(len(x[groups == g]) * (x[groups == g].mean() - grand) ** 2 for g in np.unique(groups))
    return float(ss_b / ((x - grand) ** 2).sum())


def evaluate(router: Router, X, df_te, n_boot, seed, detailed=True) -> dict:
    y, g, ids = df_te.topic.to_numpy(), df_te.lang.to_numpy(), df_te.id.to_numpy()
    p = router.predict(X)                       # language is *detected*, not given
    out = {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro")),
           "per_language_accuracy": F.group_accuracy(y, p, g),
           "accuracy_gap": F.accuracy_gap(y, p, g), "equal_opportunity_gap": F.equal_opportunity_gap(y, p, g),
           "worst_language_accuracy": F.worst_group_accuracy(y, p, g)}
    if detailed:
        for name, fn in [("accuracy_gap", F.accuracy_gap), ("equal_opportunity_gap", F.equal_opportunity_gap),
                         ("worst_language_accuracy", F.worst_group_accuracy),
                         ("overall_accuracy", lambda a, b, c: float((a == b).mean()))]:
            out[f"{name}_ci"] = F.paired_bootstrap(fn, y, p, g, ids, n_boot, seed)
        per = {}
        for lg in np.unique(g):
            m = g == lg
            yy, pp = y[m], p[m]
            per[str(lg)] = {
                "accuracy": bootstrap_ci(lambda i: (yy[i] == pp[i]).mean(), m.sum(), n_boot, seed),
                "macro_f1": bootstrap_ci(lambda i: f1_score(yy[i], pp[i], average="macro"), m.sum(),
                                         min(n_boot, 300), seed)}
        out["per_language_ci"] = per
    out["_pred"] = p
    return out


def run(cfg: dict) -> dict:
    plt = plt_setup()
    s, seed = cfg["stage3"], cfg["seed"]
    seeds = [seed + i for i in range(cfg["n_runs"])]
    set_seed(seed)
    df = load_messages(cfg)
    X = load_embeddings(cfg, "multilingual")
    Xmono = load_embeddings(cfg, "monolingual")
    te = (df.split == "test").to_numpy()
    df_te = df[te].reset_index(drop=True)
    langs_order = list(cfg["data"]["languages"])
    summary = {"train_lang_share": s["train_lang_share"]}

    # ---------------- baseline router (alpha = 0, no reweighing)
    tr = biased_train_mask(df, s["train_lang_share"], seed)
    summary["train_size_per_language"] = df[tr].lang.value_counts().to_dict()
    base = Router.fit(X[tr], df.topic[tr].to_numpy(), df.lang[tr].to_numpy(), alpha=0.0,
                      encoder_name=cfg["embeddings"]["multilingual"], seed=seed)
    ev_base = evaluate(base, X[te], df_te, s["n_boot"], seed)
    mono = Router.fit(Xmono[tr], df.topic[tr].to_numpy(), df.lang[tr].to_numpy(), alpha=0.0,
                      encoder_name=cfg["embeddings"]["monolingual"], seed=seed)
    ev_mono = evaluate(mono, Xmono[te], df_te, s["n_boot"], seed)
    for name, ev in (("baseline_multilingual", ev_base), ("baseline_monolingual", ev_mono)):
        summary[name] = {k: v for k, v in ev.items() if not k.startswith("_")}

    rows = []
    for name, ev in (("multilingual", ev_base), ("monolingual (English-only)", ev_mono)):
        for lg in langs_order:
            d = ev["per_language_ci"][lg]["accuracy"]
            rows.append({"encoder": name, "lang": lg, "acc": d["value"], "lo": d["ci_low"], "hi": d["ci_high"],
                         "macro_f1": ev["per_language_ci"][lg]["macro_f1"]["value"]})
    per_lang = pd.DataFrame(rows)
    per_lang.to_csv(table_path(cfg, "s3_per_language_accuracy.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(langs_order))
    for off, (name, g) in zip([-0.2, 0.2], per_lang.groupby("encoder", sort=False)):
        ax.bar(x + off, g.acc, 0.4, yerr=[g.acc - g.lo, g.hi - g.acc], capsize=3, label=name)
    ax.set_xticks(x, [f"{lg}\n(train n={summary['train_size_per_language'].get(lg, 0)})" for lg in langs_order])
    ax.set_ylabel("routing accuracy (95% CI)"); ax.set_ylim(0, 1); ax.legend()
    ax.set_title("Routing accuracy per language (same test messages, translated)")
    fig.savefig(fig_path(cfg, "s3_per_language_accuracy.png")); plt.close(fig)

    # ---------------- intersectional: language x message length
    p = ev_base["_pred"]
    df_te["correct"] = df_te.topic.to_numpy() == p
    df_te["length"] = np.where(df_te.text.str.split().str.len() <= s["short_words"], "short", "long")
    inter = []
    for (lg, ln), g in df_te.groupby(["lang", "length"]):
        c = g.correct.to_numpy()
        ci = bootstrap_ci(lambda i: c[i].mean(), len(c), s["n_boot"], seed)
        inter.append({"lang": lg, "length": ln, "n": len(c), **ci})
    inter = pd.DataFrame(inter)
    inter.to_csv(table_path(cfg, "s3_intersectional_language_x_length.csv"), index=False)
    worst = inter.sort_values("value").iloc[0]
    summary["intersectional"] = {"table": inter.to_dict(orient="records"),
                                 "worst_cell": f"{worst.lang} x {worst.length}",
                                 "worst_cell_accuracy": float(worst.value),
                                 "best_cell_accuracy": float(inter.value.max())}
    piv = inter.pivot(index="lang", columns="length", values="value").reindex(langs_order)
    rec = pd.crosstab(df_te.topic, df_te.lang, values=df_te.correct, aggfunc="mean").reindex(columns=langs_order)
    rec.round(3).to_csv(table_path(cfg, "s3_recall_topic_x_language.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.32 * len(rec) + 2), gridspec_kw={"width_ratios": [1, 2]})
    for a, M_, t in ((ax[0], piv, "accuracy: language x length"), (ax[1], rec, "recall: topic x language")):
        im = a.imshow(M_.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        a.set_xticks(range(M_.shape[1]), M_.columns); a.set_yticks(range(M_.shape[0]), M_.index)
        for (i, j), v in np.ndenumerate(M_.values):
            a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        a.set_title(t)
    fig.colorbar(im, ax=ax)
    fig.savefig(fig_path(cfg, "s3_intersectional.png")); plt.close(fig)

    # ---------------- proxy feature
    probe = LogisticRegression(max_iter=1000).fit(X[tr], df.lang[tr])
    lp = probe.predict(X[te])
    c = lp == df_te.lang.to_numpy()
    pcs = PCA(20, random_state=seed).fit(X[df.split == "train"]).transform(X[te])
    eta = pd.DataFrame({"pc": [f"PC{i+1}" for i in range(pcs.shape[1])],
                        "eta2_language": [eta_squared(pcs[:, i], df_te.lang.to_numpy()) for i in range(pcs.shape[1])],
                        "eta2_topic": [eta_squared(pcs[:, i], df_te.topic.to_numpy()) for i in range(pcs.shape[1])]})
    eta.round(4).to_csv(table_path(cfg, "s3_proxy_pcs.csv"), index=False)
    top = eta.sort_values("eta2_language", ascending=False).iloc[0]
    length_chars = df_te.text.str.len().to_numpy().astype(float)
    summary["proxy"] = {
        "language_probe_accuracy": bootstrap_ci(lambda i: c[i].mean(), len(c), s["n_boot"], seed),
        "strongest_language_pc": top.pc, "eta2_language": float(top.eta2_language),
        "eta2_topic_same_pc": float(top.eta2_topic),
        "eta2_message_length_by_language": eta_squared(length_chars, df_te.lang.to_numpy()),
    }
    fig, ax = plt.subplots(figsize=(9, 3.4))
    xx = np.arange(len(eta))
    ax.bar(xx - 0.2, eta.eta2_language, 0.4, label="explained by LANGUAGE", color="#e4572e")
    ax.bar(xx + 0.2, eta.eta2_topic, 0.4, label="explained by TOPIC", color="#17a398")
    ax.set_xticks(xx, eta.pc, rotation=60); ax.set_ylabel("eta squared"); ax.legend()
    ax.set_title("Proxy: principal components of the embedding that encode language")
    fig.savefig(fig_path(cfg, "s3_proxy_pcs.png")); plt.close(fig)

    # ---------------- mitigation sweep: alpha x reweighing x seeds
    rows = []
    for sd in seeds:
        trs = biased_train_mask(df, s["train_lang_share"], sd)
        w = inverse_freq_weights(df.lang[trs].to_numpy())
        for rw in (False, True):
            for a in s["alphas"]:
                r = Router.fit(X[trs], df.topic[trs].to_numpy(), df.lang[trs].to_numpy(), alpha=a,
                               sample_weight=w if rw else None, seed=sd)
                ev = evaluate(r, X[te], df_te, 0, sd, detailed=False)
                rows.append({"seed": sd, "alpha": a, "reweighing": rw, "accuracy": ev["accuracy"],
                             "accuracy_gap": ev["accuracy_gap"], "equal_opportunity_gap": ev["equal_opportunity_gap"],
                             "worst_language_accuracy": ev["worst_language_accuracy"],
                             **{f"acc_{k}": v for k, v in ev["per_language_accuracy"].items()}})
    mit = pd.DataFrame(rows)
    mit.to_csv(table_path(cfg, "s3_mitigation_runs.csv"), index=False)
    agg = mit.groupby(["reweighing", "alpha"]).agg(["mean", "std"]).drop(columns="seed")
    agg.round(4).to_csv(table_path(cfg, "s3_mitigation_tradeoff.csv"))
    means = mit.groupby(["reweighing", "alpha"]).mean(numeric_only=True).reset_index()
    best = means.sort_values(["worst_language_accuracy", "accuracy"], ascending=False).iloc[0]
    summary["mitigation"] = {
        "curve": {f"rw={rw}/alpha={a}": {c: mean_sd(g[c]) for c in
                                          ("accuracy", "accuracy_gap", "equal_opportunity_gap", "worst_language_accuracy")}
                  for (rw, a), g in mit.groupby(["reweighing", "alpha"])},
        "chosen": {"alpha": float(best.alpha), "reweighing": bool(best.reweighing)},
    }
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for rw, mk in ((False, "o-"), (True, "s--")):
        g = mit[mit.reweighing == rw].groupby("alpha")
        m_, sd_ = g.mean(numeric_only=True), g.std(numeric_only=True)
        ax[0].errorbar(m_.accuracy_gap, m_.accuracy, xerr=sd_.accuracy_gap, yerr=sd_.accuracy, fmt=mk,
                       capsize=3, label=f"centering, reweighing={rw}")
        for a, r in m_.iterrows():
            ax[0].annotate(f"a={a}", (r.accuracy_gap, r.accuracy), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax[1].errorbar(m_.index, m_.worst_language_accuracy, yerr=sd_.worst_language_accuracy, fmt=mk, capsize=3,
                       label=f"worst language, rw={rw}")
        ax[1].errorbar(m_.index, m_.accuracy, yerr=sd_.accuracy, fmt=mk, capsize=3, alpha=0.5,
                       label=f"overall, rw={rw}")
    ax[0].set_xlabel("accuracy gap between languages (lower = fairer)"); ax[0].set_ylabel("overall accuracy")
    ax[0].set_title("Accuracy vs fairness trade-off (mean ± sd, seeds)"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("alpha (strength of language centering)"); ax[1].set_ylabel("accuracy")
    ax[1].legend(fontsize=7); ax[1].set_title("Effect of mitigation strength")
    fig.savefig(fig_path(cfg, "s3_tradeoff_curve.png")); plt.close(fig)

    # ---------------- chosen mitigated model, full CIs
    w = inverse_freq_weights(df.lang[tr].to_numpy())
    mitig = Router.fit(X[tr], df.topic[tr].to_numpy(), df.lang[tr].to_numpy(), alpha=best.alpha,
                       sample_weight=w if best.reweighing else None, seed=seed)
    ev_m = evaluate(mitig, X[te], df_te, s["n_boot"], seed)
    summary["mitigated_multilingual"] = {k: v for k, v in ev_m.items() if not k.startswith("_")}
    save_json(summary, f"{cfg['paths']['results']}/stage3_summary.json")
    save_json(summary["mitigation"]["chosen"], f"{cfg['paths']['results']}/stage3_choice.json")
    print(f"[stage3] baseline gap={ev_base['accuracy_gap']:.3f}, chosen={summary['mitigation']['chosen']}")
    return summary
