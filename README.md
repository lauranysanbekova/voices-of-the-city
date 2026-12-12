# Voices of the City: routing multilingual citizen feedback

Machine Learning II (SFT6540), RK2 final project, **variant 3**. Author: Nysanbekova Laura.

**Thesis to defend:** *In multilingual text, clusters capture language before meaning.*

A city hotline receives messages in many languages. We embed the messages with sentence encoders, look for
topics without labels (Stage 1), model the embedding space with a conditional VAE and a conditional WGAN-GP
(Stage 2), check whether some languages are routed worse (Stage 3), and serve a routing API with
monitoring for new slang and new topics (Stage 4).

## Data

| | |
|---|---|
| Dataset | Amazon **MASSIVE**, scenario labels (`mteb/amazon_massive_scenario` on Hugging Face), CC BY 4.0 |
| Content | short spoken-style requests to an assistant ("wake me up at 7", "what's the weather"), 18 topics |
| Languages used | en, ru, tr, ar, sw (3 scripts, from high-resource to low-resource) |
| Sample | 3,000 train ids and 1,000 test ids, **the same ids in every language** (15,000 + 5,000 messages) |
| Personal data | none (crowd-written utterances, public dataset) |

MASSIVE is a **parallel** corpus: id 123 means the same thing in every language. So the topic mix is identical
across languages, and any language gap we measure comes from language alone, not from different content.

Encoders: `paraphrase-multilingual-MiniLM-L12-v2` (multilingual, aligned) and `all-MiniLM-L6-v2`
(English-only baseline).

## How to run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
make all                 # = python -m voices.cli all --config configs/config.yaml
```

`make all` runs: `data → embed → stage1 → stage2 → stage3 → router → drift`. The first run downloads the
dataset and both encoders (~600 MB). It takes about 30–60 min on a laptop CPU. Each step can be run on its own
(`make stage2`). The notebook `notebooks/voices_of_the_city.ipynb` shows all results. It reuses files in
`results/`; set `VOICES_RERUN=1` to recompute.

| Output | Where |
|---|---|
| Figures | `results/figures/s1_*.png … s4_*.png` |
| Tables (CSV / Markdown) | `results/tables/` |
| All numbers per stage | `results/stage{1,2,3}_summary.json`, `results/stage4_drift_summary.json` |
| Experiment tracking | MLflow, `./mlruns` (view: `make mlflow`) |
| Model versions | `models/router_v*.joblib`, `models/registry.json`, `models/CURRENT` |

Reproducibility: one seed in `configs/config.yaml` (`seed: 42`). Every random result is repeated over
`n_runs: 5` seeds and reported as mean ± sd. Intervals are 95% bootstrap (1,000 resamples; for fairness gaps
the resampling unit is the utterance id, so all translations stay together).

Offline check (no downloads, synthetic text, hashing encoder): `make smoke`. CI runs this check too. Its
numbers are **not** results.

## What each stage does

| Stage | Code | Main items |
|---|---|---|
| 1 Clustering & DR | `stage1_clustering.py` | EDA; PCA and UMAP; K-Means and GMM (+HDBSCAN); k chosen by silhouette, Davies–Bouldin, Calinski–Harabasz, BIC; ARI stability over 20 bootstraps; cluster profiles; NMI with language vs with topic; **null model** (Gaussian with the same covariance, column-permuted data) |
| 2 Generative | `models.py`, `stage2_generative.py` | conditional VAE (β sweep 0.1–4, latent plot, interpolation decoded to nearest real sentences); conditional WGAN-GP; mode-collapse test (k-NN recall, diversity ratio, conditional consistency); Fréchet distance; train-on-synthetic/test-on-real; nearest-neighbour privacy (DCR) |
| 3 Bias | `stage3_bias.py`, `fairness.py` | router trained on English-heavy history; accuracy-parity gap, equal-opportunity gap, worst-language accuracy with CIs; language × message length; proxy = language encoded in embedding PCs; mitigation = language-mean centering (α) ± reweighing, trade-off curve |
| 4 MLOps | `router.py`, `app/main.py`, `drift.py`, `train_router.py` | FastAPI `/predict` and `/health` with Pydantic validation; Dockerfile; 15 pytest tests; GitHub Actions (lint → test → build); MLflow; drift scenarios with PSI + KS |

## API

```bash
make api                                   # local, http://localhost:8000/docs
docker build -t voices-router . && docker run -p 8000:8000 voices-router
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"messages":[{"text":"разбуди меня завтра в семь"}]}'
```

The response has the topic, the confidence, the top 3 topics, the detected language, and a `needs_human_review`
flag (set when confidence < 0.5), plus a disclaimer. Invalid input gets HTTP 422: empty or blank text, more than
1,000 characters, an unknown language code, an empty batch, or more than 64 messages. `/health` returns 503 if
no model is loaded.

Before pushing, commit `models/router_v1.joblib`, `models/CURRENT` and `models/registry.json`. The CI build job
starts the container and requires `/health` to return 200.

## Monitoring and drift

`drift.py` watches four signals that need no labels: router confidence, the first principal component of the
embedding, the predicted-topic mix and the detected-language mix. It computes PSI for each (< 0.1 stable,
0.1–0.25 watch, > 0.25 act) and runs a KS test on the continuous ones. Scenarios: a normal week (control),
a **new topic** the router never saw, **new slang** rising from 0% to 100% (Latin-letter Russian,
abbreviations, emoji), and **concept drift** (same inputs, the label policy changes). Input PSI cannot see
concept drift. That case needs a labelled sample from operators.

## Rollback plan

Every trained model is an immutable file, `models/router_vN.joblib`. `models/CURRENT` names the live one, and
`models/registry.json` keeps the metrics of every version (also in MLflow).

1. **Trigger.** Roll back if any of these happen after a release:
   * `/health` fails, or the error rate is above 1%;
   * weekly PSI > 0.25 on confidence or topic mix, **and** accuracy on the operators' labelled sample drops by
     more than 5 points;
   * the worst-language accuracy falls below the previous version's value minus 5 points (fairness regression).
2. **Rollback (one command, under a minute):**
   ```bash
   python -m voices.cli models                          # list versions, * = live
   python -m voices.cli rollback --to router_v1.joblib  # point CURRENT to the previous version
   docker restart <container>                           # API reloads the model at start-up
   ```
   With images: `docker run … voices-router:<previous-git-sha>`. CI tags every image with the commit SHA.
3. **During rollback.** Route every message with `needs_human_review=true` to people. Keep logging inputs.
4. **After rollback.** Find the cause first. Data drift (new slang or topic): collect and label new examples,
   retrain, compare with `registry.json`. Concept drift (policy change): relabel, retrain. Promote the new
   version only when it is at least as good overall **and** for the worst language.

## Limitations (known before the examiner finds them)

* MASSIVE messages are short voice-assistant requests, not real complaints to a city. Topics are given by the
  dataset design.
* Parallel translations are cleaner than real multilingual traffic. Code-switching (mixing Russian and Kazakh
  in one message) is not covered. Kazakh is not in MASSIVE.
* The language detector inside the router is a probe on embeddings. It can be wrong for very short messages.
* Generative models work in the embedding space. The "generated text" is a retrieved nearest real sentence,
  not new text.

## AI use

See `AI_USAGE.md`.

## Key results

**Stage 1 — language or topic?** English-only encoder: clusters follow language (NMI 0.665 with language vs 0.169 with topic). Multilingual encoder: clusters follow topic (0.452 vs 0.116).

![Projections](results/figures/s1_projections_language_vs_topic.png)
![NMI language vs topic](results/figures/s1_nmi_language_vs_topic.png)
![Null model](results/figures/s1_null_model.png)

**Stage 2 — generative models.**

![VAE beta sweep](results/figures/s2_vae_beta_sweep.png)
![VAE vs GAN](results/figures/s2_vae_vs_gan.png)

**Stage 3 — routing accuracy per language and mitigation.**

![Per-language accuracy](results/figures/s3_per_language_accuracy.png)
![Trade-off curve](results/figures/s3_tradeoff_curve.png)
![Intersectional](results/figures/s3_intersectional.png)

**Stage 4 — drift monitoring.**

![Drift](results/figures/s4_drift.png)

All figures: `results/figures/`. Full walkthrough with outputs: `notebooks/voices_of_the_city.ipynb`.
