"""Minimal Poisson regression (IRLS) with offset and robust / cluster-robust covariance.

Pure numpy/scipy so it does not depend on statsmodels (which fails to import on some
locked-down Windows machines).
"""
import numpy as np
import pandas as pd
from scipy import stats

DUMMY_PREFIXES = ("city_", "ym_", "dow_", "year_", "moy_")


def _deviance(y, mu):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(2.0 * np.sum(t - (y - mu)))


def fit_poisson(X, y, offset=None, cluster=None, ridge=1e-8, max_iter=200, tol=1e-9):
    names = list(X.columns) if hasattr(X, "columns") else [f"x{i}" for i in range(np.asarray(X).shape[1])]
    Xv = np.asarray(X, dtype=float)
    yv = np.asarray(y, dtype=float)
    n, k = Xv.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    if n <= k:
        raise ValueError(f"fit_poisson: n={n} <= k={k}")
    R = ridge * np.eye(k)

    def mu_of(b):
        return np.exp(np.clip(Xv @ b + off, -30.0, 25.0))

    beta = np.linalg.lstsq(Xv, np.log(yv + 0.5) - off, rcond=None)[0]
    mu = mu_of(beta)
    dev = _deviance(yv, mu)
    converged = False
    for _ in range(max_iter):
        z = np.log(mu) - off + (yv - mu) / mu
        XtW = Xv.T * mu
        A = XtW @ Xv + R
        b = XtW @ z
        try:
            new = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            new = np.linalg.lstsq(A, b, rcond=None)[0]
        step = new - beta
        t = 1.0
        cand, mu_c, dev_c = beta, mu, dev
        for _ in range(25):
            c = beta + t * step
            m = mu_of(c)
            d = _deviance(yv, m)
            if np.isfinite(d) and d <= dev + 1e-10:
                cand, mu_c, dev_c = c, m, d
                break
            t /= 2.0
        change = float(np.max(np.abs(cand - beta)))
        dev_old = dev
        beta, mu, dev = cand, mu_c, dev_c
        if change < tol or abs(dev_old - dev) < 1e-10 * (abs(dev) + 1e-8):
            converged = True
            break

    XtW = Xv.T * mu
    bread = np.linalg.pinv(XtW @ Xv + R)
    r = yv - mu
    scores = Xv * r[:, None]
    if cluster is None:
        meat = scores.T @ scores
        scale = n / (n - k)
        G = None
    else:
        codes, _ = pd.factorize(pd.Series(np.asarray(cluster)))
        S = pd.DataFrame(scores).groupby(codes).sum().to_numpy()
        G = int(S.shape[0])
        meat = S.T @ S
        scale = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0
    cov = scale * bread @ meat @ bread
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    pearson = float(np.sum(r ** 2 / mu))
    return {
        "names": names, "beta": beta, "cov": cov, "se": se, "converged": converged,
        "n": n, "k": k, "G": G, "deviance": dev, "pearson": pearson,
        "dispersion": pearson / (n - k), "mu": mu,
    }


def _df(res):
    return (res["G"] - 1) if res["G"] else (res["n"] - res["k"])


def coef_ci(res, name, level=0.95):
    i = res["names"].index(name)
    b, s = float(res["beta"][i]), float(res["se"][i])
    crit = stats.t.ppf(0.5 + level / 2, max(_df(res), 1))
    p = float(2 * (1 - stats.t.cdf(abs(b / s), max(_df(res), 1)))) if s > 0 else float("nan")
    return {"beta": b, "se": s, "irr": float(np.exp(b)), "irr_lo": float(np.exp(b - crit * s)),
            "irr_hi": float(np.exp(b + crit * s)), "p": p}


def lincom(res, weights, level=0.95):
    w = np.zeros(len(res["names"]))
    for nm, v in weights.items():
        w[res["names"].index(nm)] = v
    b = float(w @ res["beta"])
    s = float(np.sqrt(max(w @ res["cov"] @ w, 0.0)))
    crit = stats.t.ppf(0.5 + level / 2, max(_df(res), 1))
    return {"beta": b, "se": s, "irr": float(np.exp(b)), "irr_lo": float(np.exp(b - crit * s)),
            "irr_hi": float(np.exp(b + crit * s))}


def prune_dummies(X, y, prefixes=DUMMY_PREFIXES):
    """Drop dummy columns whose rows have zero events (and drop those rows).

    Returns (keep_mask, X_pruned). Needed because a fixed effect with zero events has
    a coefficient of -infinity and breaks the fit.
    """
    yv = np.asarray(y, dtype=float)
    keep = np.ones(len(X), dtype=bool)
    alive = list(X.columns)
    dcols = [c for c in alive if c.startswith(prefixes)]
    for _ in range(10):
        changed = False
        for c in dcols:
            if c not in alive:
                continue
            m = keep & (X[c].to_numpy() == 1)
            if m.any() and yv[m].sum() == 0:
                keep &= ~m
                alive.remove(c)
                changed = True
        if not changed:
            break
    for c in list(alive):
        if c in dcols and X[c].to_numpy()[keep].sum() == 0:
            alive.remove(c)
    return keep, X.loc[keep, alive]
