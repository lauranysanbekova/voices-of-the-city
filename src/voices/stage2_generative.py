"""Stage 2 - Generative models on message embeddings.

* Conditional VAE (beta sweep, latent plot, interpolation)
* Conditional WGAN-GP
* Mode-collapse test, Frechet distance + k-NN precision/recall
* Train-on-Synthetic / Test-on-Real (TSTR)
* Synthetic embedding -> nearest real sentence (what did the model "say"?)
* Nearest-neighbour privacy check (distance to closest record, DCR)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import models as M
from .data import load_messages
from .embed import load_embeddings
from .utils import LANG_COLORS, fig_path, mean_sd, plt_setup, save_json, set_seed, table_path


# ----------------------------------------------------------------- metrics
def frechet_distance(A: np.ndarray, B: np.ndarray) -> float:
    """FID formula applied to sentence embeddings (lower = closer distributions)."""
    mu1, mu2 = A.mean(0), B.mean(0)
    s1, s2 = np.cov(A, rowvar=False), np.cov(B, rowvar=False)
    # tr(sqrt(s1 s2)) computed stably via the symmetric matrix sqrt(s1) s2 sqrt(s1)
    w, V = linalg.eigh(s1)
    r1 = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    tr_covmean = np.sqrt(np.clip(linalg.eigvalsh(r1 @ s2 @ r1), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def knn_precision_recall(real: np.ndarray, fake: np.ndarray, k: int) -> dict:
    """Kynkaanniemi et al. 2019. Precision = fake inside real manifold (quality);
    recall = real inside fake manifold (coverage; low recall = mode collapse)."""
    def radii(Z):
        d, _ = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
        return d[:, -1]

    r_real, r_fake = radii(real), radii(fake)
    d_fr, i_fr = NearestNeighbors(n_neighbors=1).fit(real).kneighbors(fake)
    d_rf, i_rf = NearestNeighbors(n_neighbors=1).fit(fake).kneighbors(real)
    return {"precision": float((d_fr[:, 0] <= r_real[i_fr[:, 0]]).mean()),
            "recall": float((d_rf[:, 0] <= r_fake[i_rf[:, 0]]).mean())}


def diversity_ratio(real: np.ndarray, fake: np.ndarray, y_real, y_fake, rng, n: int = 200) -> float:
    """Mean within-class pairwise distance, fake / real. ~1 good, << 1 = collapse."""
    ratios = []
    for c in np.unique(y_real):
        a, b = real[y_real == c], fake[y_fake == c]
        if len(a) < 3 or len(b) < 3:
            continue
        a = a[rng.choice(len(a), min(n, len(a)), replace=False)]
        b = b[rng.choice(len(b), min(n, len(b)), replace=False)]
        pd_a = np.linalg.norm(a[:, None] - a[None], axis=-1).mean()
        pd_b = np.linalg.norm(b[:, None] - b[None], axis=-1).mean()
        ratios.append(pd_b / pd_a)
    return float(np.mean(ratios))


def dcr_privacy(train: np.ndarray, holdout: np.ndarray, synth: np.ndarray) -> dict:
    """Distance to Closest Record. If synthetic points are much closer to the training
    records than genuinely new real points (holdout) are, the model is copying."""
    nn_train = NearestNeighbors(n_neighbors=2).fit(train)
    d_syn = nn_train.kneighbors(synth, n_neighbors=1)[0][:, 0]
    d_hold = nn_train.kneighbors(holdout, n_neighbors=1)[0][:, 0]
    d_tt = nn_train.kneighbors(train)[0][:, 1]           # train->train (excluding itself)
    # fair comparison: a train subset of the SAME size as the holdout set
    sub = np.random.default_rng(0).choice(len(train), size=min(len(train), len(holdout)), replace=False)
    d_syn_sub = NearestNeighbors(n_neighbors=1).fit(train[sub]).kneighbors(synth)[0][:, 0]
    d_syn_hold = NearestNeighbors(n_neighbors=1).fit(holdout).kneighbors(synth)[0][:, 0]
    thr = np.percentile(d_tt, 1)
    return {"dcr_synth_to_train_median": float(np.median(d_syn)),
            "dcr_holdout_to_train_median": float(np.median(d_hold)),
            "share_synth_closer_to_train_than_holdout": float((d_syn_sub < d_syn_hold).mean()),   # ~0.5 = no memorisation
            "near_copies_share": float((d_syn < thr).mean()),
            "near_copy_threshold": float(thr)}


# ----------------------------------------------------------------- evaluation bundle
def evaluate_synthetic(name, S, y_s, ctx, seed) -> dict:
    rng = np.random.default_rng(seed)
    Xtr, Xte, yte = ctx["Xtr"], ctx["Xte"], ctx["yte"]
    pca = ctx["pca"]
    out = {"model": name, "seed": seed}
    out["frechet_distance"] = frechet_distance(Xte, S)
    out.update(knn_precision_recall(pca.transform(Xte), pca.transform(S), ctx["k"]))
    out["diversity_ratio"] = diversity_ratio(Xte, S, yte, y_s, rng)
    out["conditional_consistency"] = float(accuracy_score(y_s, ctx["clf_real"].predict(S)))
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(S, y_s)
    pred = clf.predict(Xte)
    out["tstr_accuracy"] = float(accuracy_score(yte, pred))
    out["tstr_macro_f1"] = float(f1_score(yte, pred, average="macro"))
    langs = ctx["lang_probe"].predict(S)
    for lg in ctx["lang_names"]:
        out[f"lang_share_{lg}"] = float((langs == lg).mean())
    out.update(dcr_privacy(Xtr, Xte, S))
    out["mode_collapse_flag"] = bool(out["recall"] < 0.2 or out["diversity_ratio"] < 0.5)
    return out


def nearest_sentences(S, ctx, k=1):
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(ctx["X_all_raw"])
    raw = ctx["scaler"].inverse_transform(S)
    d, i = nn.kneighbors(raw)
    return d[:, 0], i[:, 0]


# ----------------------------------------------------------------- main
def run(cfg: dict) -> dict:
    plt = plt_setup()
    s, seed = cfg["stage2"], cfg["seed"]
    seeds = [seed + i for i in range(cfg["n_runs"])]
    set_seed(seed)
    df = load_messages(cfg)
    Xraw = load_embeddings(cfg, "multilingual")
    topics = sorted(df.topic.unique())
    t2i = {t: i for i, t in enumerate(topics)}
    y = df.topic.map(t2i).to_numpy()
    tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
    scaler = StandardScaler().fit(Xraw[tr])
    X = scaler.transform(Xraw).astype(np.float32)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    n_cond = len(topics)

    ctx = {
        "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte, "k": s["knn_k"], "scaler": scaler,
        "pca": PCA(n_components=min(32, X.shape[1]), random_state=seed).fit(Xtr),
        "clf_real": LogisticRegression(max_iter=1000).fit(Xtr, ytr),
        "lang_probe": LogisticRegression(max_iter=1000).fit(Xtr, df.lang[tr]),
        "lang_names": sorted(df.lang.unique()), "X_all_raw": Xraw,
    }
    trtr = ctx["clf_real"].predict(Xte)
    summary = {"trtr_accuracy": float(accuracy_score(yte, trtr)),
               "trtr_macro_f1": float(f1_score(yte, trtr, average="macro")),
               "real_test_reference": {"frechet_distance_train_vs_test": frechet_distance(Xte, Xtr),
                                       **knn_precision_recall(ctx["pca"].transform(Xte),
                                                              ctx["pca"].transform(Xtr), s["knn_k"])}}

    # ------------- VAE beta sweep (n_runs seeds each)
    rows, vae_models, curves = [], {}, {}
    for beta in s["betas"]:
        for sd in seeds:
            set_seed(sd)
            vae, hist = M.train_cvae(Xtr, ytr, n_cond, beta, s["latent_dim"], s["hidden"], s["epochs"],
                                     s["batch_size"], s["lr"], sd)
            ev = M.cvae_evaluate(vae, Xte, yte)
            S = M.cvae_sample(vae, ytr, sd)
            row = evaluate_synthetic(f"CVAE(beta={beta})", S, ytr, ctx, sd)
            # how much LANGUAGE is left in the latent once the TOPIC is given as condition?
            # random split by utterance id -> halves share no utterance and have the same topic mix
            lang_te, id_te = df.lang[te].to_numpy(), df.id[te].to_numpy()
            ids_a = np.random.default_rng(seed).permutation(np.unique(id_te))[: len(np.unique(id_te)) // 2]
            ha = np.isin(id_te, ids_a)
            probe_acc = LogisticRegression(max_iter=1000).fit(ev["mu"][ha], lang_te[ha]) \
                .score(ev["mu"][~ha], lang_te[~ha])
            row.update(beta=beta, recon_mse=ev["recon_mse"], kl=ev["kl"], active_units=ev["active_units"],
                       latent_lang_probe_acc=float(probe_acc))
            rows.append(row)
            if sd == seed:
                vae_models[beta], curves[f"beta={beta}"] = vae, hist
    vae_df = pd.DataFrame(rows)
    vae_df.to_csv(table_path(cfg, "s2_vae_beta_sweep_runs.csv"), index=False)
    sweep = vae_df.groupby("beta")[["recon_mse", "kl", "active_units", "frechet_distance", "precision",
                                    "recall", "tstr_accuracy", "latent_lang_probe_acc"]].agg(["mean", "std"])
    sweep.round(4).to_csv(table_path(cfg, "s2_vae_beta_sweep.csv"))
    summary["vae_beta_sweep"] = {str(b): {c: mean_sd(g[c]) for c in
                                          ("recon_mse", "kl", "active_units", "frechet_distance", "recall",
                                           "tstr_accuracy", "latent_lang_probe_acc")}
                                 for b, g in vae_df.groupby("beta")}

    fig, ax = plt.subplots(1, 4, figsize=(17, 3.5))
    for a, col, title in zip(ax, ["recon_mse", "kl", "active_units", "tstr_accuracy"],
                             ["Reconstruction MSE (test)", "KL divergence", "Active latent units",
                              "TSTR accuracy"]):
        g = vae_df.groupby("beta")[col]
        a.errorbar(g.mean().index, g.mean(), yerr=g.std(), marker="o", capsize=3)
        a.set_xscale("log"); a.set_xlabel("beta"); a.set_title(title)
    ax[3].axhline(summary["trtr_accuracy"], color="grey", ls="--", label="train on real")
    ax[3].legend()
    fig.suptitle("VAE beta sweep (mean ± sd over seeds)")
    fig.savefig(fig_path(cfg, "s2_vae_beta_sweep.png")); plt.close(fig)

    # ------------- latent space plot (main beta)
    vae = vae_models[s["main_beta"]]
    mu = M.cvae_evaluate(vae, Xte, yte)["mu"]
    Z2 = PCA(2, random_state=seed).fit_transform(mu)
    lt = df.lang[te].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for lg in np.unique(lt):
        ax[0].scatter(Z2[lt == lg, 0], Z2[lt == lg, 1], s=3, alpha=0.6, color=LANG_COLORS.get(lg), label=lg)
    ax[0].legend(markerscale=4); ax[0].set_title("CVAE latent (PCA of mu) - colour = language")
    ax[1].scatter(Z2[:, 0], Z2[:, 1], s=3, alpha=0.6, c=yte, cmap="tab20")
    ax[1].set_title("same latent - colour = topic (topic is the condition)")
    fig.savefig(fig_path(cfg, "s2_vae_latent.png")); plt.close(fig)

    # ------------- interpolation between two real messages
    tdf = df[te].reset_index(drop=True)
    langs = cfg["data"]["languages"]
    common = tdf.topic.value_counts().index
    a_idx = tdf.index[(tdf.lang == langs[0]) & (tdf.topic == common[0])][0]
    b_idx = tdf.index[(tdf.lang == langs[min(1, len(langs) - 1)]) & (tdf.topic == common[1])][0]
    za, zb = mu[a_idx], mu[b_idx]
    ca, cb = M.one_hot([yte[a_idx]], n_cond)[0].numpy(), M.one_hot([yte[b_idx]], n_cond)[0].numpy()
    import torch
    steps = np.linspace(0, 1, s["interpolation_steps"])
    with torch.no_grad():
        Zs = torch.tensor(np.array([(1 - t) * za + t * zb for t in steps]), dtype=torch.float32)
        Cs = torch.tensor(np.array([(1 - t) * ca + t * cb for t in steps]), dtype=torch.float32)
        dec = vae.decode(Zs, Cs).numpy()
    d, i = nearest_sentences(dec, ctx)
    interp = pd.DataFrame({"t": steps.round(2), "nearest_real_text": df.text.iloc[i].values,
                           "lang": df.lang.iloc[i].values, "topic": df.topic.iloc[i].values,
                           "cosine_distance": d.round(3)})
    interp.to_csv(table_path(cfg, "s2_vae_interpolation.csv"), index=False)
    summary["interpolation"] = {"from": f"[{tdf.lang[a_idx]}] {tdf.text[a_idx]} ({tdf.topic[a_idx]})",
                                "to": f"[{tdf.lang[b_idx]}] {tdf.text[b_idx]} ({tdf.topic[b_idx]})",
                                "path": interp.to_dict(orient="records")}

    # ------------- conditional WGAN-GP (n_runs seeds)
    gan_rows, gan_hist, G0 = [], {}, None
    for sd in seeds:
        set_seed(sd)
        G, hist = M.train_wgan_gp(Xtr, ytr, n_cond, s["gan_noise_dim"], s["hidden"], s["gan_steps"],
                                  s["batch_size"], s["gan_n_critic"], s["gan_lambda_gp"], sd)
        S = M.gan_sample(G, ytr, sd)
        gan_rows.append(evaluate_synthetic("CWGAN-GP", S, ytr, ctx, sd))
        gan_hist[sd] = hist
        if sd == seed:
            G0 = G
    gan_df = pd.DataFrame(gan_rows)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for sd, h in gan_hist.items():
        ax.plot(np.linspace(0, s["gan_steps"], len(h["w_distance"])), h["w_distance"], lw=1, label=f"seed {sd}")
    ax.set_xlabel("generator step"); ax.set_ylabel("critic estimate of W-distance")
    ax.set_title("WGAN-GP training stability (all seeds)"); ax.legend(fontsize=7)
    fig.savefig(fig_path(cfg, "s2_gan_training.png")); plt.close(fig)

    # ------------- VAE vs GAN comparison table (main beta)
    comp = pd.concat([vae_df[vae_df.beta == s["main_beta"]], gan_df], ignore_index=True)
    comp.to_csv(table_path(cfg, "s2_vae_vs_gan_runs.csv"), index=False)
    metric_cols = ["frechet_distance", "precision", "recall", "diversity_ratio", "conditional_consistency",
                   "tstr_accuracy", "tstr_macro_f1", "dcr_synth_to_train_median",
                   "share_synth_closer_to_train_than_holdout", "near_copies_share"] + \
                  [f"lang_share_{lg}" for lg in ctx["lang_names"]]
    summary["vae_vs_gan"] = {m: {c: mean_sd(g[c]) for c in metric_cols} | {
        "mode_collapse_flag_any_seed": bool(g.mode_collapse_flag.any())} for m, g in comp.groupby("model")}
    summary["privacy_reference_dcr_holdout_to_train_median"] = float(comp.dcr_holdout_to_train_median.iloc[0])
    comp.groupby("model")[metric_cols].agg(["mean", "std"]).round(4).T.to_csv(table_path(cfg, "s2_vae_vs_gan.csv"))

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    for a, col in zip(ax, ["frechet_distance", "recall", "tstr_accuracy"]):
        g = comp.groupby("model")[col]
        a.bar(g.mean().index, g.mean(), yerr=g.std(), capsize=4, color=["#2a6fdb", "#e4572e"])
        a.set_title(col)
    ax[2].axhline(summary["trtr_accuracy"], color="grey", ls="--", label="train on real"); ax[2].legend()
    fig.savefig(fig_path(cfg, "s2_vae_vs_gan.png")); plt.close(fig)

    # ------------- what do synthetic embeddings "say"? nearest real sentence
    rows = []
    for name, sampler in [("CVAE", lambda yy: M.cvae_sample(vae, yy, seed)), ("CWGAN-GP", lambda yy: M.gan_sample(G0, yy, seed))]:
        yy = np.array([t2i[t] for t in common[:6] for _ in range(2)])
        S = sampler(yy)
        d, i = nearest_sentences(S, ctx)
        for k in range(len(yy)):
            rows.append({"model": name, "requested_topic": topics[yy[k]], "nearest_real_text": df.text.iloc[i[k]],
                         "nearest_lang": df.lang.iloc[i[k]], "nearest_topic": df.topic.iloc[i[k]],
                         "cosine_distance": round(float(d[k]), 3)})
    pd.DataFrame(rows).to_csv(table_path(cfg, "s2_synthetic_nearest_sentences.csv"), index=False)

    # language composition plot
    fig, ax = plt.subplots(figsize=(7, 3.5))
    lgs = ctx["lang_names"]; x = np.arange(len(lgs))
    real_share = df[tr].lang.value_counts(normalize=True).reindex(lgs).to_numpy()
    ax.bar(x - 0.27, real_share, 0.27, label="real train", color="grey")
    for off, (m, g) in zip([0, 0.27], comp.groupby("model")):
        ax.bar(x + off, [g[f"lang_share_{lg}"].mean() for lg in lgs], 0.27, label=m)
    ax.set_xticks(x, lgs); ax.set_ylabel("share (language probe)"); ax.legend()
    ax.set_title("Which language do synthetic embeddings look like?")
    fig.savefig(fig_path(cfg, "s2_synthetic_language_share.png")); plt.close(fig)

    save_json(summary, f"{cfg['paths']['results']}/stage2_summary.json")
    print("[stage2] done")
    return summary
