import numpy as np

from voices import fairness as F
from voices.router import Router
from voices.utils import bootstrap_ci


def test_bootstrap_ci_contains_mean(rng):
    x = rng.normal(5, 1, 400)
    ci = bootstrap_ci(lambda i: x[i].mean(), len(x), 500, 0)
    assert ci["ci_low"] < 5 < ci["ci_high"]


def test_fairness_metrics_known_values():
    y = np.array(["a", "a", "b", "b"] * 2)
    p = np.array(["a", "a", "b", "b", "a", "b", "b", "a"])
    g = np.array(["en"] * 4 + ["ru"] * 4)
    assert F.group_accuracy(y, p, g) == {"en": 1.0, "ru": 0.5}
    assert F.accuracy_gap(y, p, g) == 0.5
    assert F.worst_group_accuracy(y, p, g) == 0.5
    assert F.equal_opportunity_gap(y, p, g) == 0.5


def test_centering_alpha_zero_is_identity(smoke_df, smoke_emb):
    tr = (smoke_df.split == "train").to_numpy()
    r = Router.fit(smoke_emb[tr], smoke_df.topic[tr].to_numpy(), smoke_df.lang[tr].to_numpy(), alpha=0.0)
    assert np.allclose(r.transform(smoke_emb[:10]), smoke_emb[:10])
    r.alpha = 1.0
    Xt = r.transform(smoke_emb[tr], smoke_df.lang[tr].to_numpy())
    # after full centering every language has the same mean
    means = [Xt[smoke_df.lang[tr].to_numpy() == lg].mean(0) for lg in ["en", "ru", "tr"]]
    assert np.allclose(means[0], means[1], atol=1e-5) and np.allclose(means[0], means[2], atol=1e-5)


def test_cvae_trains_and_loss_decreases(rng):
    from voices.models import cvae_sample, train_cvae

    X = rng.normal(size=(300, 12)).astype(np.float32)
    y = rng.integers(0, 3, 300)
    model, hist = train_cvae(X, y, 3, beta=1.0, latent=4, hidden=32, epochs=15, batch=64, lr=1e-2, seed=0)
    assert hist[-1] < hist[0]
    assert cvae_sample(model, y[:5], 0).shape == (5, 12)


def test_null_model_gives_no_topic_signal(rng):
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score

    topics = rng.integers(0, 5, 1000)
    noise = rng.normal(size=(1000, 8))
    lab = KMeans(5, n_init=5, random_state=0).fit_predict(noise)
    assert normalized_mutual_info_score(topics, lab) < 0.05
