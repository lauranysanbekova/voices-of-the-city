"""Stage 4 - monitoring: drift simulation with PSI and the Kolmogorov-Smirnov test.

Signals watched in production (no labels needed):
  * max confidence of the router               -> PSI + KS
  * first principal component of the embedding -> PSI + KS   (input / data drift)
  * distribution of predicted topics           -> categorical PSI
  * distribution of detected languages         -> categorical PSI
Accuracy is computed too, but in reality labels arrive late (operator corrections).

Scenarios: control (no drift) | new topic appears | new slang (gradual) | concept drift.
Rule of thumb: PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 act.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .data import load_messages
from .embed import get_encoder, load_embeddings
from .router import Router, current_model_path
from .utils import fig_path, plt_setup, save_json, set_seed

EPS = 1e-4


# ----------------------------------------------------------------- statistics
def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins taken from the reference."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(((c - r) * np.log(c / r)).sum())


def psi_categorical(reference, current) -> float:
    cats = sorted(set(reference) | set(current))
    r = pd.Series(reference).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = pd.Series(current).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(((c - r) * np.log(c / r)).sum())


def ks(reference, current) -> dict:
    t = ks_2samp(reference, current)
    return {"statistic": float(t.statistic), "p_value": float(t.pvalue)}


def psi_level(v: float) -> str:
    return "stable" if v < 0.1 else ("watch" if v < 0.25 else "ACT")


# ----------------------------------------------------------------- reference & monitor
def reference_stats(router: Router, X: np.ndarray, seed: int = 0) -> dict:
    from sklearn.decomposition import PCA

    pca = PCA(n_components=3, random_state=seed).fit(X)
    P = router.predict_proba(X)
    return {"pca_mean": pca.mean_, "pca_components": pca.components_,
            "confidence": P.max(1), "pc1": (X - pca.mean_) @ pca.components_[0],
            "topics": router.clf.classes_[P.argmax(1)], "langs": router.detect_language(X)}


def monitor(router: Router, X: np.ndarray, ref: dict, bins: int = 10) -> dict:
    P = router.predict_proba(X)
    conf = P.max(1)
    pc1 = (X - ref["pca_mean"]) @ ref["pca_components"][0]
    topics = router.clf.classes_[P.argmax(1)]
    langs = router.detect_language(X)
    out = {"psi_confidence": psi(ref["confidence"], conf, bins), "psi_pc1": psi(ref["pc1"], pc1, bins),
           "psi_topic_mix": psi_categorical(ref["topics"], topics),
           "psi_language_mix": psi_categorical(ref["langs"], langs),
           "ks_confidence": ks(ref["confidence"], conf), "ks_pc1": ks(ref["pc1"], pc1),
           "mean_confidence": float(conf.mean()), "share_low_confidence": float((conf < 0.5).mean())}
    out["alert"] = max(out["psi_confidence"], out["psi_pc1"], out["psi_topic_mix"]) > 0.25
    return out


# ----------------------------------------------------------------- slang simulator
_TRANSLIT = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                     ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "i", "k", "l", "m", "n", "o", "p", "r",
                      "s", "t", "u", "f", "h", "c", "ch", "sh", "sch", "", "y", "", "e", "yu", "ya"]))
_SLANG = ["pls", "plz", "asap", "bro", "lol", "rn", "idk", "😅", "🙏", "!!!", "??", "srsly"]


def slangify(text: str, rng: np.random.Generator) -> str:
    """New-style messages: Cyrillic written in Latin letters, chat abbreviations, emoji,
    dropped vowels and no punctuation. Deterministic given the generator."""
    t = text.lower()
    if re.search("[а-яё]", t) and rng.random() < 0.8:
        t = "".join(_TRANSLIT.get(ch, ch) for ch in t)
    words = t.split()
    words = [re.sub(r"(?<=\w)[aeiou](?=\w)", "", w) if len(w) > 5 and rng.random() < 0.4 else w for w in words]
    for _ in range(rng.integers(1, 3)):
        words.insert(int(rng.integers(0, len(words) + 1)), _SLANG[rng.integers(len(_SLANG))])
    return re.sub(r"[.,]", "", " ".join(words))


# ----------------------------------------------------------------- scenarios
def run(cfg: dict) -> dict:
    plt = plt_setup()
    seed, dcfg = cfg["seed"], cfg["drift"]
    set_seed(seed)
    rng = np.random.default_rng(seed)
    df = load_messages(cfg)
    X = load_embeddings(cfg, "multilingual")
    router = Router.load(current_model_path(cfg["paths"]["models"]))
    te = df[df.split == "test"]
    # RANDOM split: MASSIVE ids are ordered by topic
    ids = np.random.default_rng(seed).permutation(np.sort(te.id.unique()))
    half_a = te.id.isin(ids[: len(ids) // 2]).to_numpy()
    A, B = te[half_a], te[~half_a]
    XA, XB = X[A.index], X[B.index]
    ref = reference_stats(router, XA, seed)
    res = {"model_version": router.version}

    def acc(r, Xc, y):
        return float((r.predict(Xc) == np.asarray(y)).mean())

    # 1. control: new week of normal traffic
    res["control"] = monitor(router, XB, ref, dcfg["psi_bins"]) | {"accuracy": acc(router, XB, B.topic)}

    # 2. new topic: a router that has never seen `new_topic`
    topic = dcfg["new_topic"] if dcfg["new_topic"] in set(df.topic) else df.topic.value_counts().index[-1]
    trm = (df.split == "train").to_numpy() & (df.topic != topic).to_numpy()
    old = Router.fit(X[trm], df.topic[trm].to_numpy(), df.lang[trm].to_numpy(), alpha=router.alpha, seed=seed)
    A_no, B_no = A[A.topic != topic], B[B.topic != topic]
    B_new = B[B.topic == topic]
    n_new = int(dcfg["new_topic_share"] / (1 - dcfg["new_topic_share"]) * len(B_no))
    B_new = B_new.sample(min(n_new, len(B_new)), random_state=seed)
    cur = pd.concat([B_no, B_new])
    ref_old = reference_stats(old, X[A_no.index], seed)
    res["new_topic"] = monitor(old, X[cur.index], ref_old, dcfg["psi_bins"]) | {
        "topic": topic, "share_of_stream": len(B_new) / len(cur),
        "mean_conf_on_new_topic": float(old.predict_proba(X[B_new.index]).max(1).mean()),
        "mean_conf_on_known_topics": float(old.predict_proba(X[B_no.index]).max(1).mean())}

    # 3. new slang, rising gradually over windows
    slang_texts = [slangify(t, rng) for t in B.text]
    XB_slang = get_encoder(cfg["embeddings"]["multilingual"]).encode(slang_texts)
    timeline = []
    for w in range(dcfg["n_windows"]):
        frac = w / (dcfg["n_windows"] - 1)
        pick = rng.random(len(B)) < frac
        Xc = np.where(pick[:, None], XB_slang, XB)
        timeline.append({"window": w, "slang_share": frac,
                         **{k: v for k, v in monitor(router, Xc, ref, dcfg["psi_bins"]).items() if not isinstance(v, dict)},
                         "ks_pc1_p": ks(ref["pc1"], (Xc - ref["pca_mean"]) @ ref["pca_components"][0])["p_value"],
                         "accuracy": acc(router, Xc, B.topic)})
    tl = pd.DataFrame(timeline)
    res["slang_timeline"] = tl.to_dict(orient="records")
    res["slang_examples"] = [{"original": o, "slang": s_} for o, s_ in list(zip(B.text, slang_texts))[:: max(1, len(B) // 8)][:8]]
    first = tl[tl.alert]
    res["slang_first_alert_window"] = int(first.window.iloc[0]) if len(first) else None

    # 4. concept drift: same inputs, the *meaning* of a label changes (policy change:
    #    the biggest topic is now handled by the team of the second biggest topic)
    t1, t2 = B.topic.value_counts().index[:2]
    y_new = B.topic.replace({t1: t2})
    res["concept_drift"] = monitor(router, XB, ref, dcfg["psi_bins"]) | {
        "relabelled": f"{t1} -> {t2}", "accuracy_old_labels": acc(router, XB, B.topic),
        "accuracy_new_labels": acc(router, XB, y_new)}

    # ---------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    for col in ("psi_confidence", "psi_pc1", "psi_topic_mix", "psi_language_mix"):
        ax[0].plot(tl.slang_share, tl[col], marker="o", label=col)
    ax[0].axhline(0.1, color="orange", ls="--", lw=1); ax[0].axhline(0.25, color="red", ls="--", lw=1)
    ax[0].set_xlabel("share of messages written in new slang"); ax[0].set_ylabel("PSI"); ax[0].legend(fontsize=8)
    ax[0].set_title("Gradual slang drift: PSI (orange = watch, red = act)")
    a2 = ax[0].twinx(); a2.plot(tl.slang_share, tl.accuracy, "k:", label="accuracy (needs labels)")
    a2.set_ylabel("accuracy", color="k"); a2.legend(loc="center right", fontsize=8)
    scen = pd.DataFrame({k: {m: res[k][m] for m in ("psi_confidence", "psi_pc1", "psi_topic_mix", "psi_language_mix")}
                         for k in ("control", "new_topic", "concept_drift")}).T
    scen.loc["slang_100%"] = tl.iloc[-1][["psi_confidence", "psi_pc1", "psi_topic_mix", "psi_language_mix"]].astype(float)
    scen.plot.bar(ax=ax[1], rot=0); ax[1].axhline(0.25, color="red", ls="--", lw=1)
    ax[1].set_title("PSI by scenario (concept drift is invisible to input PSI)")
    fig.savefig(fig_path(cfg, "s4_drift.png")); plt.close(fig)

    save_json(res, f"{cfg['paths']['results']}/stage4_drift_summary.json")
    print("[drift] control alert:", res["control"]["alert"], "| new topic PSI conf:",
          round(res["new_topic"]["psi_confidence"], 3), "| slang first alert window:", res["slang_first_alert_window"])
    return res
