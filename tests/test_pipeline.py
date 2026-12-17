"""Sweep, surrogate and inverse design (small and fast; no GPU needed)."""

import numpy as np
import pytest

from chiplet_si.channel import DEFAULT_FREQS
from chiplet_si.geometry import MM, PARAM_NAMES, TECH_RANGES, UM
from chiplet_si.optimize import Scenario, band_metrics, solver_metrics, surrogate_search
from chiplet_si.surrogate import (
    FLOOR_DB,
    KNNSurrogate,
    MLPSurrogate,
    error_report,
    features,
    targets,
)
from chiplet_si.sweep import load_dataset, run_sweep, sample_designs

NF = len(DEFAULT_FREQS)


def test_sampled_designs_respect_ranges_and_seed():
    a = sample_designs("organic", 64, seed=3)
    b = sample_designs("organic", 64, seed=3)
    assert a == b
    assert a != sample_designs("organic", 64, seed=4)
    for g in a:
        for name in PARAM_NAMES:
            lo, hi = TECH_RANGES["organic"][name]
            assert lo <= getattr(g, name) <= hi
    with pytest.raises(ValueError):
        sample_designs("glass", 4, seed=0)


def test_tiny_sweep_writes_consistent_dataset(tmp_path):
    out = tmp_path / "s.npz"
    stats = run_sweep(4, out, seed=0, workers=1, split=(0.5, 0.25, 0.25))
    d = load_dataset(out)
    assert stats["designs"] == 8 and d["curves"].shape == (8, 4, NF)
    assert d["params"].shape == (8, len(PARAM_NAMES))
    assert sorted(stats["splits"].values()) == [2, 2, 4]
    assert np.all(np.abs(d["curves"]) <= 1.0 + 1e-6)  # passive, so |S| <= 1


def test_features_and_targets():
    params = np.array([[2 * UM, 2 * UM, 1 * UM, 2 * UM, 3.5, 0.005, 2 * MM]])
    X = features(params, np.array([0]))
    assert X.shape == (1, 12) and X[0, -2:].tolist() == [1.0, 0.0]
    curves = np.zeros((1, 4, NF), dtype=complex)
    curves[0, 2] = 0.5
    Y = targets(curves)
    assert Y.min() == FLOOR_DB  # exact zeros are clipped, not -inf
    assert Y[0, 2 * NF] == pytest.approx(20 * np.log10(0.5))


def test_knn_reproduces_training_points():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(50, 3)), rng.normal(size=(50, 4))
    np.testing.assert_allclose(KNNSurrogate(k=3).fit(X, Y).predict(X[:5]), Y[:5], atol=1e-6)


def test_mlp_learns_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(400, 3))
    Y = np.column_stack([np.sin(2 * X[:, 0]), X[:, 1] * X[:, 2]])
    m = MLPSurrogate(hidden=64, depth=2, epochs=150, device="cpu").fit(X[:300], Y[:300],
                                                                       X[300:], Y[300:])
    base = np.abs(Y[300:] - Y[:300].mean(0)).mean()
    assert np.abs(m.predict(X[300:]) - Y[300:]).mean() < 0.3 * base
    m.save(tmp_path / "m.pt")
    m2 = MLPSurrogate.load(tmp_path / "m.pt")
    np.testing.assert_allclose(m2.predict(X[:10]), m.predict(X[:10]), atol=1e-5)


def test_error_report_per_curve():
    Y = np.zeros((3, 4 * NF))
    P = Y.copy()
    P[:, 2 * NF :] += 1.0
    rep = error_report(Y, P, DEFAULT_FREQS)
    assert rep["s11"]["mae_db"] == 0 and rep["s31_thru"]["mae_db"] == 1.0


def test_band_metrics_only_look_below_nyquist():
    f = np.array([1e9, 2e9, 3e9])
    m = band_metrics(np.array([1.0, 2.0, 9.0]), np.array([-30, -20, 0.0]),
                     np.array([-40, -35, 0.0]), f, 2e9)
    assert m.tolist() == [2.0, -20.0, -35.0]


SC = Scenario(tech="organic", t=12 * UM, h=25 * UM, er=3.4, tand=0.01, length=5 * MM,
              rate_gtps=16.0, il_max_db=3.0, fext_max_db=-15.0, next_max_db=-12.0)


class ConstantModel:
    """Fake surrogate predicting the same curves for every design."""

    def __init__(self, il, fext, nxt):
        self.y = np.concatenate([np.full(NF, -30.0), np.full(NF, nxt), np.full(NF, -il),
                                 np.full(NF, fext)])

    def predict(self, X):
        return np.tile(self.y, (len(X), 1))


def test_surrogate_search_returns_only_solver_verified_designs():
    # An over-optimistic surrogate says the tightest corner of the grid passes. The solver
    # disagrees, so the search must keep verifying and give up rather than return it.
    optimistic = ConstantModel(il=0.0, fext=-90.0, nxt=-90.0)
    tight = Scenario(**{**SC.__dict__, "fext_max_db": -60.0, "next_max_db": -60.0})
    out = surrogate_search(tight, optimistic, n_grid=12, max_verify=3)
    assert not out.found and out.solver_calls == 3


def test_surrogate_search_skips_solver_when_nothing_predicted_feasible():
    out = surrogate_search(SC, ConstantModel(il=50.0, fext=0.0, nxt=0.0), n_grid=12)
    assert not out.found and out.solver_calls == 0


def test_surrogate_search_result_meets_budget_per_solver():
    out = surrogate_search(SC, ConstantModel(il=0.0, fext=-90.0, nxt=-90.0), n_grid=12,
                           max_verify=144)
    assert out.found
    m = solver_metrics(SC, out.w, out.s)
    assert m[0] <= SC.il_max_db and m[1] <= SC.fext_max_db and m[2] <= SC.next_max_db
