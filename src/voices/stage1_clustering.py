"""Stage 1 - Unsupervised learning: clustering + dimensionality reduction.

Question: do clusters of multilingual messages follow LANGUAGE or TOPIC?

* EDA
* DR: PCA (linear) and UMAP (non-linear, fitted on PCA-50 scores)
* Clustering: K-Means and Gaussian Mixture (+ HDBSCAN as a density-based check)
* k chosen by 4 criteria: silhouette, Davies-Bouldin, Calinski-Harabasz, GMM BIC
* Stability: Adjusted Rand Index over 20 bootstrap samples
* Plain-language cluster profiles
* Trap: a null model (structureless data) clustered with the same pipeline
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from .data import load_messages
from .embed import load_embeddings
from .utils import LANG_COLORS, fig_path, mean_sd, plt_setup, save_json, set_seed, table_path

ENCODERS = ("multilingual", "monolingual")


# ----------------------------------------------------------------- building blocks
def fit_umap(Z: np.ndarray, n_components: int, n_neighbors: int, seed: int) -> np.ndarray:
    import umap

    return umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=0.0,
                     metric="euclidean", random_state=seed).fit_transform(Z)


def cluster(R: np.ndarray, method: str, k: int, seed: int):
    """Returns (labels, fitted model)."""
    if method == "kmeans":
        m = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(R)
        return m.labels_, m
    if method == "gmm":
        m = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed,
                            reg_covar=1e-4).fit(R)
        return m.predict(R), m
    raise ValueError(method)


def sil(R, labels, n, seed):
    if len(set(labels)) < 2:
        return float("nan")
    return float(silhouette_score(R, labels, sample_size=min(n, len(R)), random_state=seed))


def lang_entropy(langs: pd.Series, n_total: int) -> float:
    """Normalised entropy of language shares (1 = perfectly mixed, 0 = single language)."""
    p = langs.value_counts(normalize=True).to_numpy()
    if len(p) <= 1 or n_total <= 1:
        return 0.0
    return float(-(p * np.log(p)).sum() / np.log(n_total))


# ----------------------------------------------------------------- k selection
def select_k(reps: dict, cfg: dict, seed: int) -> tuple[pd.DataFrame, dict]:
    s = cfg["stage1"]
    ks = list(range(s["k_min"], s["k_max"] + 1, s["k_step"]))
    rows = []
    for rep_name, R in reps.items():
        for k in ks:
            lab, _ = cluster(R, "kmeans", k, seed)
            gm = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed,
                                 reg_covar=1e-4).fit(R)
            rows.append({
                "rep": rep_name, "k": k,
                "silhouette": sil(R, lab, s["silhouette_sample"], seed),
                "davies_bouldin": davies_bouldin_score(R, lab),
                "calinski_harabasz": calinski_harabasz_score(R, lab),
                "gmm_bic": gm.bic(R),
            })
    tab = pd.DataFrame(rows)
    choice = {}
    for rep_name, g in tab.groupby("rep"):
        picks = {
            "silhouette": int(g.loc[g.silhouette.idxmax(), "k"]),
            "davies_bouldin": int(g.loc[g.davies_bouldin.idxmin(), "k"]),
            "calinski_harabasz": int(g.loc[g.calinski_harabasz.idxmax(), "k"]),
            "gmm_bic": int(g.loc[g.gmm_bic.idxmin(), "k"]),
        }
        picks["final_k_median"] = int(np.median(list(picks.values())))
        choice[rep_name] = picks
    return tab, choice


# ----------------------------------------------------------------- profiles
def ctfidf_terms(texts: pd.Series, labels: np.ndarray, top: int = 6) -> dict:
    cv = CountVectorizer(token_pattern=r"(?u)\b\w\w+\b", max_features=20000, lowercase=True)
    X = cv.fit_transform(texts)
    vocab = np.array(cv.get_feature_names_out())
    uniq = np.unique(labels)
    tf = np.vstack([np.asarray(X[labels == c].sum(axis=0)).ravel() for c in uniq]).astype(float)
    tf = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)
    avg = tf.sum(axis=0) / len(uniq)
    score = tf * np.log(1 + 1 / np.maximum(avg, 1e-12))
    return {int(c): vocab[np.argsort(-score[i])[:top]].tolist() for i, c in enumerate(uniq)}


def profile_clusters(df: pd.DataFrame, R: np.ndarray, labels: np.ndarray, centers) -> pd.DataFrame:
    terms = ctfidf_terms(df["text"], labels)
    rows = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        sub = df.iloc[idx]
        tshare = sub["topic"].value_counts(normalize=True)
        lshare = sub["lang"].value_counts(normalize=True)
        ent = lang_entropy(sub["lang"], df["lang"].nunique())
        d = np.linalg.norm(R[idx] - centers[c], axis=1)
        reps = [f"[{sub.iloc[i].lang}] {sub.iloc[i].text}" for i in np.argsort(d)[:3]]
        kind = ("topic cluster (languages mixed)" if ent > 0.8
                else f"LANGUAGE cluster (mostly {lshare.index[0]})" if lshare.iloc[0] > 0.6
                else "mixed")
        second = f", then '{tshare.index[1]}' ({tshare.iloc[1]:.0%})" if len(tshare) > 1 else ""
        plain = (f"{len(idx)} messages, mainly '{tshare.index[0]}' ({tshare.iloc[0]:.0%}){second}. "
                 f"Languages: " + ", ".join(f"{k} {v:.0%}" for k, v in lshare.items())
                 + f". Verdict: {kind}.")
        rows.append({"cluster": int(c), "size": len(idx), "top_topic": tshare.index[0],
                     "topic_share": round(float(tshare.iloc[0]), 3), "top_lang": lshare.index[0],
                     "lang_share": round(float(lshare.iloc[0]), 3), "lang_entropy": round(ent, 3),
                     "kind": kind, "key_terms": ", ".join(terms[int(c)]),
                     "examples": " | ".join(reps), "plain_language": plain})
    return pd.DataFrame(rows).sort_values("size", ascending=False)


# ----------------------------------------------------------------- stability
def bootstrap_stability(R: np.ndarray, method: str, k: int, n_boot: int, seed: int) -> list[float]:
    ref, _ = cluster(R, method, k, seed)
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(R), len(R))
        _, m = cluster(R[idx], method, k, seed + b + 1)
        aris.append(adjusted_rand_score(ref, m.predict(R)))
    return aris


# ----------------------------------------------------------------- main
def run(cfg: dict) -> dict:
    plt = plt_setup()
    s, seed = cfg["stage1"], cfg["seed"]
    seeds = [seed + i for i in range(cfg["n_runs"])]
    set_seed(seed)
    df = load_messages(cfg)
    langs = df["lang"].to_numpy()
    topics = df["topic"].to_numpy()
    summary: dict = {}

    # ---------------- EDA
    eda = {
        "n_messages": len(df), "n_languages": int(df.lang.nunique()), "n_topics": int(df.topic.nunique()),
        "per_split_lang": df.groupby(["split", "lang"]).size().unstack().to_dict(),
        "words_per_message": df.assign(w=df.text.str.split().str.len()).groupby("lang")["w"]
        .describe()[["mean", "50%", "max"]].round(2).to_dict(),
        "chars_per_message": df.assign(c=df.text.str.len()).groupby("lang")["c"].mean().round(1).to_dict(),
    }
    summary["eda"] = eda
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    df[df.lang == df.lang.iloc[0]].topic.value_counts().plot.bar(ax=ax[0], color="#2a6fdb")
    ax[0].set_title("Topic counts (identical in every language: parallel data)")
    order = list(df.lang.unique())
    ax[1].boxplot([df[df.lang == lg].text.str.len() for lg in order], tick_labels=order, showfliers=False)
    ax[1].set_title("Message length (characters) by language")
    fig.savefig(fig_path(cfg, "s1_eda.png")); plt.close(fig)

    # ---------------- representations
    reps_by_enc, pca_by_enc = {}, {}
    for enc in ENCODERS:
        X = load_embeddings(cfg, enc)
        pca = PCA(n_components=min(s["pca_dim"], X.shape[1]), random_state=seed).fit(X)
        Zp = pca.transform(X)
        pca_by_enc[enc] = (pca, Zp)
        reps_by_enc[enc] = {
            "pca": Zp,
            "umap": {sd: fit_umap(Zp, s["umap_dim"], s["umap_neighbors"], sd) for sd in seeds},
        }
        summary.setdefault("pca_explained_variance", {})[enc] = float(pca.explained_variance_ratio_.sum())

    # ---------------- k selection (multilingual encoder, the production candidate)
    main_reps = {"pca": reps_by_enc["multilingual"]["pca"], "umap": reps_by_enc["multilingual"]["umap"][seed]}
    ktab, kchoice = select_k(main_reps, cfg, seed)
    ktab.to_csv(table_path(cfg, "s1_k_selection.csv"), index=False)
    summary["k_selection"] = kchoice
    K = kchoice["umap"]["final_k_median"]
    summary["k_final"] = K
    summary["n_true_topics"] = int(df.topic.nunique())
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for j, crit in enumerate(["silhouette", "davies_bouldin", "calinski_harabasz", "gmm_bic"]):
        for rep, g in ktab.groupby("rep"):
            ax[j].plot(g.k, g[crit], marker="o", label=rep)
        ax[j].axvline(K, color="grey", ls="--", lw=1)
        ax[j].set_title(crit + (" (lower better)" if crit in ("davies_bouldin", "gmm_bic") else ""))
        ax[j].set_xlabel("k")
    ax[0].legend()
    fig.suptitle(f"Choosing k: dashed line = median of 4 criteria on UMAP = {K}")
    fig.savefig(fig_path(cfg, "s1_k_selection.png")); plt.close(fig)

    # ---------------- language vs topic: every encoder x representation x method x seed
    rows = []
    for enc in ENCODERS:
        for rep in ("pca", "umap"):
            for method in ("kmeans", "gmm"):
                for sd in seeds:
                    R = reps_by_enc[enc]["pca"] if rep == "pca" else reps_by_enc[enc]["umap"][sd]
                    lab, _ = cluster(R, method, K, sd)
                    rows.append({"encoder": enc, "rep": rep, "method": method, "seed": sd,
                                 "silhouette": sil(R, lab, s["silhouette_sample"], sd),
                                 "nmi_topic": normalized_mutual_info_score(topics, lab),
                                 "nmi_lang": normalized_mutual_info_score(langs, lab),
                                 "ari_topic": adjusted_rand_score(topics, lab)})
        # density-based check
        R = reps_by_enc[enc]["umap"][seed]
        hl = HDBSCAN(min_cluster_size=max(20, len(R) // 200)).fit_predict(R)
        mask = hl >= 0
        summary.setdefault("hdbscan", {})[enc] = {
            "n_clusters": int(hl.max() + 1), "noise_share": float(1 - mask.mean()),
            "nmi_topic": float(normalized_mutual_info_score(topics[mask], hl[mask])),
            "nmi_lang": float(normalized_mutual_info_score(langs[mask], hl[mask]))}
    res = pd.DataFrame(rows)
    res.to_csv(table_path(cfg, "s1_language_vs_topic_runs.csv"), index=False)
    agg = res.groupby(["encoder", "rep", "method"]).agg(
        silhouette_mean=("silhouette", "mean"), silhouette_sd=("silhouette", "std"),
        nmi_topic_mean=("nmi_topic", "mean"), nmi_topic_sd=("nmi_topic", "std"),
        nmi_lang_mean=("nmi_lang", "mean"), nmi_lang_sd=("nmi_lang", "std"),
        ari_topic_mean=("ari_topic", "mean")).reset_index().round(4)
    agg.to_csv(table_path(cfg, "s1_language_vs_topic.csv"), index=False)
    summary["language_vs_topic"] = agg.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(10, 4))
    lab_ = agg.encoder.str[:5] + "/" + agg.rep + "/" + agg.method
    x = np.arange(len(agg))
    ax.bar(x - 0.2, agg.nmi_topic_mean, 0.4, yerr=agg.nmi_topic_sd, label="NMI with TOPIC", color="#17a398")
    ax.bar(x + 0.2, agg.nmi_lang_mean, 0.4, yerr=agg.nmi_lang_sd, label="NMI with LANGUAGE", color="#e4572e")
    ax.set_xticks(x, lab_, rotation=30, ha="right"); ax.set_ylabel("NMI (mean ± sd, 5 seeds)")
    ax.set_title(f"What do the clusters capture? (k = {K})"); ax.legend()
    fig.savefig(fig_path(cfg, "s1_nmi_language_vs_topic.png")); plt.close(fig)

    # ---------------- 2-D pictures (PCA and UMAP) coloured by language and by topic
    topic_codes = pd.Categorical(topics).codes
    fig, ax = plt.subplots(2, 4, figsize=(18, 8.5))
    for i, enc in enumerate(ENCODERS):
        Z2u = fit_umap(pca_by_enc[enc][1], 2, s["umap_neighbors"], seed)
        Z2p = pca_by_enc[enc][1][:, :2]
        for j, (Z2, name) in enumerate([(Z2p, "PCA"), (Z2u, "UMAP")]):
            a = ax[i, 2 * j]
            for lg in np.unique(langs):
                m = langs == lg
                a.scatter(Z2[m, 0], Z2[m, 1], s=2, alpha=0.5, color=LANG_COLORS.get(lg), label=lg)
            a.set_title(f"{enc} - {name} - colour = language"); a.legend(markerscale=5, fontsize=7)
            b = ax[i, 2 * j + 1]
            b.scatter(Z2[:, 0], Z2[:, 1], s=2, alpha=0.5, c=topic_codes, cmap="tab20")
            b.set_title(f"{enc} - {name} - colour = topic")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(fig_path(cfg, "s1_projections_language_vs_topic.png")); plt.close(fig)

    # ---------------- stability (20 bootstrap samples)
    stab = {}
    for enc in ENCODERS:
        for rep in ("pca", "umap"):
            R = reps_by_enc[enc]["pca"] if rep == "pca" else reps_by_enc[enc]["umap"][seed]
            for method in ("kmeans", "gmm"):
                aris = bootstrap_stability(R, method, K, s["n_bootstrap"], seed)
                stab[f"{enc}/{rep}/{method}"] = {**mean_sd(aris), "values": aris}
    summary["bootstrap_stability_ari"] = {k: {kk: v[kk] for kk in ("mean", "sd", "n")} for k, v in stab.items()}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.boxplot([v["values"] for v in stab.values()], tick_labels=list(stab), showmeans=True)
    ax.set_ylabel("ARI vs full-data clustering"); ax.tick_params(axis="x", rotation=30)
    ax.set_title(f"Stability over {s['n_bootstrap']} bootstrap samples (k = {K})")
    fig.savefig(fig_path(cfg, "s1_bootstrap_stability.png")); plt.close(fig)

    # ---------------- plain-language profiles (multilingual & monolingual, UMAP + K-Means)
    for enc in ENCODERS:
        R = reps_by_enc[enc]["umap"][seed]
        lab, m = cluster(R, "kmeans", K, seed)
        prof = profile_clusters(df, R, lab, m.cluster_centers_)
        prof.to_csv(table_path(cfg, f"s1_profiles_{enc}.csv"), index=False)
        with open(table_path(cfg, f"s1_profiles_{enc}.md"), "w", encoding="utf-8") as f:
            f.write(f"# Cluster profiles - {enc} encoder, UMAP + K-Means, k={K}\n\n")
            for r in prof.itertuples():
                f.write(f"**Cluster {r.cluster}** - {r.plain_language}\n\n"
                        f"- key terms: {r.key_terms}\n- examples: {r.examples}\n\n")
        summary.setdefault("profile_kinds", {})[enc] = prof["kind"].str.split(" ").str[0].value_counts().to_dict()
        comp = pd.crosstab(lab, df["lang"], normalize="index")
        fig, ax = plt.subplots(figsize=(5, 0.28 * K + 1.5))
        im = ax.imshow(comp.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(comp.shape[1]), comp.columns); ax.set_ylabel("cluster")
        ax.set_title(f"Language share inside each cluster\n({enc})"); fig.colorbar(im)
        fig.savefig(fig_path(cfg, f"s1_cluster_language_share_{enc}.png")); plt.close(fig)

    # ---------------- TRAP: null model
    Zp = pca_by_enc["multilingual"][1]
    real_R = reps_by_enc["multilingual"]["umap"][seed]
    real_lab, _ = cluster(real_R, "kmeans", K, seed)
    null_rows, null_pics = [], {}
    for r in range(s["null_runs"]):
        rng = np.random.default_rng(seed + 100 + r)
        nulls = {
            "gaussian_same_cov": rng.multivariate_normal(Zp.mean(0), np.cov(Zp, rowvar=False), size=len(Zp)),
            "column_permuted": np.column_stack([rng.permutation(Zp[:, j]) for j in range(Zp.shape[1])]),
        }
        for name, N in nulls.items():
            NR = fit_umap(N, s["umap_dim"], s["umap_neighbors"], seed + r)
            lab, _ = cluster(NR, "kmeans", K, seed + r)
            labp, _ = cluster(N, "kmeans", K, seed + r)
            boot = bootstrap_stability(NR, "kmeans", K, 5, seed + r)
            null_rows.append({"null": name, "run": r,
                              "silhouette_umap": sil(NR, lab, s["silhouette_sample"], seed),
                              "silhouette_pca": sil(N, labp, s["silhouette_sample"], seed),
                              "stability_ari": float(np.mean(boot)),
                              "nmi_topic": normalized_mutual_info_score(topics, lab)})
            if r == 0:
                null_pics[name] = (fit_umap(N, 2, s["umap_neighbors"], seed), lab)
    null = pd.DataFrame(null_rows)
    null.to_csv(table_path(cfg, "s1_null_model.csv"), index=False)
    real_lab_p, _ = cluster(Zp, "kmeans", K, seed)
    summary["null_model"] = {
        "real": {"silhouette_umap": sil(real_R, real_lab, s["silhouette_sample"], seed),
                 "silhouette_pca": sil(Zp, real_lab_p, s["silhouette_sample"], seed),
                 "stability_ari": summary["bootstrap_stability_ari"]["multilingual/umap/kmeans"]["mean"],
                 "nmi_topic": float(normalized_mutual_info_score(topics, real_lab))},
        **{name: {c: mean_sd(g[c]) for c in ("silhouette_umap", "silhouette_pca", "stability_ari", "nmi_topic")}
           for name, g in null.groupby("null")},
    }
    Z2_real = fit_umap(Zp, 2, s["umap_neighbors"], seed)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].scatter(Z2_real[:, 0], Z2_real[:, 1], s=2, c=real_lab, cmap="tab20")
    ax[0].set_title(f"REAL data, UMAP + K-Means\nsilhouette={summary['null_model']['real']['silhouette_umap']:.2f}")
    for a, (name, (Z2, lab)) in zip(ax[1:], null_pics.items()):
        a.scatter(Z2[:, 0], Z2[:, 1], s=2, c=lab, cmap="tab20")
        sv = summary["null_model"][name]["silhouette_umap"]["mean"]
        a.set_title(f"NULL: {name} (no structure)\nsilhouette={sv:.2f}")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Trap: UMAP + K-Means also produces neat-looking clusters on pure noise")
    fig.savefig(fig_path(cfg, "s1_null_model.png")); plt.close(fig)

    save_json(summary, f"{cfg['paths']['results']}/stage1_summary.json")
    print(f"[stage1] k={K}; results -> {cfg['paths']['results']}")
    return summary
