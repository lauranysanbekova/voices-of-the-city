"""Shared fixtures: a tiny offline dataset + router built with the hashing encoder
(no downloads, so the tests run in CI in seconds)."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from voices.data import make_smoke
from voices.embed import get_encoder
from voices.router import Router, set_current

SMOKE_CFG = {"seed": 0, "data": {"languages": ["en", "ru", "tr"], "n_ids_train": 120, "n_ids_test": 40}}


@pytest.fixture(scope="session")
def smoke_df():
    return make_smoke(SMOKE_CFG)


@pytest.fixture(scope="session")
def smoke_emb(smoke_df):
    return get_encoder("hash").encode(smoke_df.text.tolist())


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, smoke_df, smoke_emb):
    d = tmp_path_factory.mktemp("models")
    tr = (smoke_df.split == "train").to_numpy()
    r = Router.fit(smoke_emb[tr], smoke_df.topic[tr].to_numpy(), smoke_df.lang[tr].to_numpy(),
                   alpha=0.5, encoder_name="hash", version="vtest")
    r.save(d / "router_vtest.joblib")
    set_current(d, "router_vtest.joblib")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def client(model_dir, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def rng():
    return np.random.default_rng(0)
