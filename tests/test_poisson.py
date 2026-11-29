import numpy as np
import pandas as pd
from src.poisson import fit_poisson, prune_dummies, coef_ci


def test_recovers_coefficients_with_offset():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.normal(size=n)
    expo = rng.integers(5, 50, n).astype(float)
    y = rng.poisson(expo * np.exp(-2.0 + 0.7 * x))
    X = pd.DataFrame({"const": 1.0, "x": x})
    r = fit_poisson(X, y, offset=np.log(expo))
    assert r["converged"]
    assert abs(r["beta"][0] - (-2.0)) < 0.1
    assert abs(r["beta"][1] - 0.7) < 0.05
    ci = coef_ci(r, "x")
    assert ci["irr_lo"] < np.exp(0.7) < ci["irr_hi"]


def test_cluster_se_runs():
    rng = np.random.default_rng(2)
    n = 1500
    g = rng.integers(0, 12, n)
    x = rng.normal(size=n)
    y = rng.poisson(np.exp(0.1 + 0.3 * x))
    r = fit_poisson(pd.DataFrame({"const": 1.0, "x": x}), y, cluster=g)
    assert r["G"] == 12 and np.all(np.isfinite(r["se"]))


def test_prune_drops_zero_event_groups():
    df = pd.DataFrame({"const": 1.0, "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                       "city_A": [1, 1, 0, 0, 0, 0], "city_B": [0, 0, 1, 1, 0, 0]}, dtype=float)
    y = np.array([0, 0, 3, 1, 2, 2])
    keep, Xp = prune_dummies(df, y)
    assert "city_A" not in Xp.columns and "city_B" in Xp.columns
    assert keep.sum() == 4
