import numpy as np

from voices.drift import psi, psi_categorical, slangify


def test_psi_identical_is_small(rng):
    x = rng.normal(size=5000)
    assert psi(x, rng.normal(size=5000)) < 0.02


def test_psi_detects_shift(rng):
    assert psi(rng.normal(size=5000), rng.normal(1.0, 1, size=5000)) > 0.25


def test_psi_categorical_new_category():
    ref = ["a"] * 50 + ["b"] * 50
    assert psi_categorical(ref, ref) < 1e-6
    assert psi_categorical(ref, ["a"] * 40 + ["b"] * 30 + ["new"] * 30) > 0.25


def test_slangify_deterministic_and_transliterates():
    a = slangify("будет ли дождь завтра", np.random.default_rng(1))
    b = slangify("будет ли дождь завтра", np.random.default_rng(1))
    assert a == b and a != "будет ли дождь завтра"
