"""Q1: how has each topic's share of headlines changed over time, vs cricket and Bollywood?

IMPORTANT data caveat (discovered in the data, see q1_regimes.csv): the archive is not a consistent sample over time.
Early years have few and highly variable headlines per day; from ~2011/12 volume sits at a hard cap (700/day) and
from 2019 at 500/day. So the primary trend analysis uses only the stable-cap window; earlier years are shown as
unreliable context. Shares are compositional (a topic can only gain if others lose), and we test robustness to
(a) the 2019 cap change and (b) category composition (direct standardisation to fixed category weights).
"""
import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

from .config import ROOT, DATA_PROCESSED
from .utils import update_results
from . import panel as P
from .poisson import fit_poisson, prune_dummies, coef_ci

log = logging.getLogger(__name__)
SRC = "Source: Times of India headlines (Harvard Dataverse, doi 10.7910/DVN/DPQMQH)"
TOPICS = ["air_pollution", "water_crisis", "farmer_distress", "cricket", "bollywood"]
ISSUES = ["air_pollution", "water_crisis", "farmer_distress"]
ROBUST = ["air_pollution_strict", "pollution_broad", "water_broad", "farmer_broad"]   # stricter / looser tag definitions
LAST_FULL_YEAR = 2019


def _save(fig, path):
    fig.text(0.01, -0.02, SRC, fontsize=7, color="gray")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def detect_regimes(daily):
    """Per-year volume table + stable-window start, all derived from the data."""
    d = daily[daily["n_total"] > 0].copy()
    d["year"] = d["date"].dt.year
    d["yr_max"] = d.groupby("year")["n_total"].transform("max")
    d["near_cap"] = d["n_total"] >= 0.95 * d["yr_max"]
    ys = d.groupby("year").agg(days=("n_total", "size"), mean_per_day=("n_total", "mean"), sd=("n_total", "std"),
                               min=("n_total", "min"), max=("n_total", "max"), near_cap_share=("near_cap", "mean")).reset_index()
    ys["cv"] = ys["sd"] / ys["mean_per_day"]
    top = ys.loc[ys["year"] <= LAST_FULL_YEAR, "mean_per_day"].max()
    ys["stable"] = (ys["mean_per_day"] >= 0.6 * top) & ((ys["near_cap_share"] >= 0.9) | (ys["cv"] <= 0.10))
    full = ys[ys["year"] <= LAST_FULL_YEAR]
    start = None
    for y in sorted(full["year"]):
        if full.loc[full["year"] >= y, "stable"].all():
            start = int(y)
            break
    ys["cap_change_vs_prev_year"] = ys["max"].pct_change()
    ys["regime"] = np.where(ys["year"] < (start if start else 9999), "thin/variable archive", "stable cap")
    return ys, start


def _monthly(m):
    m = m.copy()
    m["ym"] = pd.to_datetime(m["ym"])
    m = m[m["n_total"] > 0].copy()
    m["year"] = m["ym"].dt.year
    for t in TOPICS + ["covid"]:
        if t in m:
            m[f"s_{t}"] = 1000 * m[t] / m["n_total"]
    return m


def _annual(m):
    a = m.groupby("year")[["n_total"] + [t for t in TOPICS + ["covid"] if t in m]].sum()
    n_months = m.groupby("year").size()
    a = a[n_months.reindex(a.index) == 12]
    return a, {t: 1000 * a[t] / a["n_total"] for t in TOPICS + ["covid"] if t in a}


def _trend(mw, topic):
    d = mw.copy()
    d["yr"] = d["year"] - d["year"].mean()
    d["moy"] = d["ym"].dt.strftime("%m")
    X = P.design_matrix(d, ["yr"], ["moy"])
    y = d[topic].to_numpy(float)
    keep, Xp = prune_dummies(X, y)
    r = fit_poisson(Xp, y[keep], np.log(d["n_total"].to_numpy(float))[keep], cluster=d["year"].to_numpy()[keep])
    ci = coef_ci(r, "yr")
    ny = d["year"].nunique()
    return {"irr_per_year": ci["irr"], "irr_lo95": ci["irr_lo"], "irr_hi95": ci["irr_hi"], "p": ci["p"],
            "implied_change_over_window": ci["irr"] ** (ny - 1), "years": int(ny), "converged": bool(r["converged"]),
            "note": "Poisson on monthly counts, log(total) offset, month-of-year effects, SE clustered by year (few clusters: approximate)"}


def _boot_year_ratio(mm, topic, y1, y0, rng, n_boot=2000):
    a, b = mm[mm["year"] == y1], mm[mm["year"] == y0]
    if len(a) < 6 or len(b) < 6:
        return np.nan, np.nan, np.nan
    ta, na, tb, nb = (a[topic].to_numpy(float), a["n_total"].to_numpy(float), b[topic].to_numpy(float), b["n_total"].to_numpy(float))
    ia = rng.integers(0, len(a), (n_boot, len(a)))
    ib = rng.integers(0, len(b), (n_boot, len(b)))
    sa, sb = ta[ia].sum(1) / na[ia].sum(1), tb[ib].sum(1) / nb[ib].sum(1)
    ok = sb > 0
    pt = (ta.sum() / na.sum()) / (tb.sum() / nb.sum()) if tb.sum() > 0 else np.nan
    if ok.sum() < 100:
        return float(pt), np.nan, np.nan
    r = sa[ok] / sb[ok]
    return float(pt), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main(proc_dir=None, out_dir=None):
    proc = Path(proc_dir) if proc_dir else DATA_PROCESSED
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    figd, tabd = out / "figures", out / "tables"
    figd.mkdir(parents=True, exist_ok=True)
    tabd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    res = {}

    daily = pd.read_parquet(proc / "agg_daily.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    ys, start = detect_regimes(daily)
    ys.to_csv(tabd / "q1_regimes.csv", index=False)
    mt = _monthly(pd.read_parquet(proc / "agg_monthly.parquet"))
    ann, shares = _annual(mt)
    if start is None or start > LAST_FULL_YEAR - 3:
        log.warning("no stable window of >=4 years detected; falling back to all complete years")
        start = int(ann.index.min())
    win_years = [y for y in ann.index if start <= y <= LAST_FULL_YEAR]
    res["regimes"] = {
        "stable_window": [int(win_years[0]), int(win_years[-1])],
        "rule": "year is 'stable' if mean headlines/day >= 60% of the highest yearly mean and (>=90% of days are within 5% of that year's max, or CV <= 0.10)",
        "by_year": ys[["year", "mean_per_day", "min", "max", "cv", "near_cap_share", "stable", "regime"]].to_dict("records"),
        "interpretation": ("Headlines per day are low and erratic before the stable window, then sit at a hard cap (about 700/day; about "
                           "500/day from 2019). The archive is a fixed-size daily sample, so shares are compositional, and early-year "
                           "'trends' mostly reflect how the dataset was assembled.")}

    # annual share table (all complete years, with regime label)
    atab = pd.DataFrame({t: shares[t] for t in shares}).round(3)
    atab["n_headlines"] = ann["n_total"]
    atab["regime"] = [ys.set_index("year").loc[y, "regime"] if y in set(ys["year"]) else "" for y in atab.index]
    atab.to_csv(tabd / "q1_annual_shares.csv")
    mw = mt[mt["year"].isin(win_years)].copy()

    # ---------- trends in the stable window (+ sensitivity without 2019) ----------
    trend, trend_x19 = {}, {}
    for t in TOPICS:
        try:
            trend[t] = _trend(mw, t)
            sub = mw[mw["year"] <= 2018]
            if sub["year"].nunique() >= 4:
                trend_x19[t] = _trend(sub, t)
        except Exception as e:
            trend[t] = {"error": str(e)}
    rob = {}
    for t in ROBUST:
        if t in mw.columns:
            try:
                rob[t] = _trend(mw, t)
            except Exception as e:
                rob[t] = {"error": str(e)}
    res["trend_robustness_tag_variants"] = rob
    res["trend_stable_window"] = trend
    res["trend_stable_window_excl_2019"] = trend_x19
    pd.DataFrame({k: {a: b for a, b in v.items() if not isinstance(b, str)} for k, v in trend.items()}).T.to_csv(tabd / "q1_trend_stable.csv")
    first, last = win_years[0], win_years[-1]
    prob = sum(ann.loc[y, ISSUES].sum() for y in [first])
    res["issues_vs_entertainment"] = {
        y: float(ann.loc[y, ISSUES].sum() / (ann.loc[y, "cricket"] + ann.loc[y, "bollywood"])) for y in win_years}
    res["share_per1000_first_last"] = {t: {"first_year": int(first), "first": float(shares[t].loc[first]), "last_year": int(last),
                                           "last": float(shares[t].loc[last])} for t in TOPICS}

    # ---------- 2019 cap-change check ----------
    rows = []
    for t in TOPICS:
        yoy = {}
        for y in win_years[1:]:
            pt, lo, hi = _boot_year_ratio(mw, t, y, y - 1, rng)
            yoy[y] = (pt, lo, hi)
        if 2019 in yoy:
            others = [abs(np.log(v[0])) for k, v in yoy.items() if k != 2019 and np.isfinite(v[0]) and v[0] > 0]
            m19 = abs(np.log(yoy[2019][0])) if np.isfinite(yoy[2019][0]) and yoy[2019][0] > 0 else np.nan
            rank = int(1 + sum(o > m19 for o in others)) if np.isfinite(m19) else None
            rows.append({"topic": t, "ratio_2019_vs_2018": yoy[2019][0], "lo95": yoy[2019][1], "hi95": yoy[2019][2],
                         "rank_of_abs_change_among_yoy": rank, "n_yoy_changes": len(others) + 1,
                         "other_yoy_ratio_min": float(min(v[0] for k, v in yoy.items() if k != 2019 and np.isfinite(v[0]))) if others else None,
                         "other_yoy_ratio_max": float(max(v[0] for k, v in yoy.items() if k != 2019 and np.isfinite(v[0]))) if others else None})
    capb = pd.DataFrame(rows)
    capb.to_csv(tabd / "q1_cap_break.csv", index=False)
    res["cap_break_2019"] = {"rows": capb.to_dict("records"),
                             "note": "rank 1 = the 2018->2019 change is the largest year-on-year move; a large move for every topic would suggest the cap change, not the news, drives it"}

    # ---------- composition: direct standardisation to fixed category weights ----------
    mc = pd.read_parquet(proc / "agg_monthly_topcat.parquet")
    mc["ym"] = pd.to_datetime(mc["ym"])
    mc["year"] = mc["ym"].dt.year
    cat_year = mc.groupby(["year", "top_cat"])[["n_total"] + TOPICS].sum().reset_index()
    cw = cat_year[cat_year["year"].isin(win_years)].groupby("top_cat")["n_total"].sum()
    wts = cw / cw.sum()
    adj_rows = []
    for y in win_years:
        cy = cat_year[cat_year["year"] == y].set_index("top_cat")
        cats = [c for c in wts.index if c in cy.index and cy.loc[c, "n_total"] > 0]
        w = wts[cats] / wts[cats].sum()
        row = {"year": y, "weight_covered": float(wts[cats].sum())}
        for t in TOPICS:
            row[f"raw_{t}"] = float(shares[t].loc[y])
            row[f"adj_{t}"] = float(1000 * (w * (cy.loc[cats, t] / cy.loc[cats, "n_total"])).sum())
        adj_rows.append(row)
    adj = pd.DataFrame(adj_rows)
    adj.to_csv(tabd / "q1_composition_adjusted.csv", index=False)
    top_cats = list(cw.sort_values(ascending=False).index[:5])
    wc = cat_year[cat_year["year"].isin(win_years) & cat_year["top_cat"].isin(top_cats)].copy()
    for t in TOPICS:
        wc[f"{t}_per1000"] = np.where(wc["n_total"] > 0, 1000 * wc[t] / wc["n_total"].where(wc["n_total"] > 0), np.nan)
    wc[["year", "top_cat", "n_total"] + [f"{t}_per1000" for t in TOPICS]].round(3).to_csv(tabd / "q1_within_category.csv", index=False)
    comp = {}
    for t in TOPICS:
        yv = adj["year"].to_numpy(float)
        sl = lambda v: float(stats.linregress(yv, np.asarray(v, float))[0])
        comp[t] = {"raw_first_last": [float(adj[f"raw_{t}"].iloc[0]), float(adj[f"raw_{t}"].iloc[-1])],
                   "adjusted_first_last": [float(adj[f"adj_{t}"].iloc[0]), float(adj[f"adj_{t}"].iloc[-1])],
                   "raw_slope_per_year": sl(adj[f"raw_{t}"]), "adjusted_slope_per_year": sl(adj[f"adj_{t}"])}
    res["composition_adjusted"] = {"category_weights": {k: float(v) for k, v in wts.items()}, "by_topic": comp,
                                   "note": "adjusted = category-specific topic shares re-weighted to fixed average category weights over the window"}

    # ---------- burstiness ----------
    brow = []
    for t in TOPICS:
        for y in win_years:
            g = mw[mw["year"] == y]
            if len(g) == 12 and g[t].sum() > 0:
                top2 = g[t].nlargest(2).sum() / g[t].sum()
                s = g[f"s_{t}"]
                brow.append({"topic": t, "year": y, "top2_month_share": float(top2), "cv_monthly_share": float(s.std() / s.mean()) if s.mean() > 0 else np.nan,
                             "annual_count": float(g[t].sum())})
    bt = pd.DataFrame(brow)
    bt.to_csv(tabd / "q1_burstiness.csv", index=False)
    res["burstiness"] = {"mean_top2_month_share": bt.groupby("topic")["top2_month_share"].mean().to_dict(),
                         "mean_cv": bt.groupby("topic")["cv_monthly_share"].mean().to_dict(),
                         "note": "an even spread of 12 months gives a top-2 share of about 0.17; higher means coverage arrives in bursts"}

    # ---------- peak months with sample headlines ----------
    try:
        tg = pd.read_parquet(proc / "headlines_tagged.parquet", columns=["date", "text_lc"] + ISSUES)
        tg["ym"] = pd.to_datetime(tg["date"]).dt.to_period("M").dt.start_time
        prow = []
        for t in ISSUES:
            top = mw.nlargest(5, f"s_{t}")
            for _, r in top.iterrows():
                sub = tg[(tg["ym"] == r["ym"]) & tg[t].astype(bool)]
                samp = sub["text_lc"].sample(min(5, len(sub)), random_state=42).tolist() if len(sub) else []
                prow.append({"topic": t, "month": r["ym"].strftime("%Y-%m"), "share_per1000": float(r[f"s_{t}"]),
                             "count": int(r[t]), "sample_headlines": " | ".join(str(x) for x in samp)})
        pd.DataFrame(prow).to_csv(tabd / "q1_peak_months.csv", index=False)
        res["peak_months"] = [{k: v for k, v in x.items() if k != "sample_headlines"} for x in prow]
        del tg
    except Exception as e:
        log.warning("peak months skipped: %s", e)

    # ---------- STL on the stable window ----------
    stl_trend = {}
    try:
        from statsmodels.tsa.seasonal import STL
        full_idx = pd.date_range(mw["ym"].min(), mw["ym"].max(), freq="MS")
        if len(full_idx) == len(mw):
            for t in TOPICS:
                s = pd.Series(mw[f"s_{t}"].to_numpy(), index=full_idx)
                f = STL(s, period=12, robust=True).fit()
                stl_trend[t] = f.trend
                seas = f.seasonal
                res.setdefault("seasonal_strength", {})[t] = float(max(0, 1 - f.resid.var() / (f.seasonal + f.resid).var()))
    except Exception as e:
        log.warning("STL skipped: %s", e)

    # ================= figures =================
    shade_end = pd.Timestamp(f"{first}-01-01")
    # 1 volume regimes
    fig, ax = plt.subplots(figsize=(10, 5))
    cols = ["tab:blue" if st else "tab:gray" for st in ys["stable"]]
    ax.bar(ys["year"], ys["mean_per_day"], color=cols)
    ax.vlines(ys["year"], ys["min"], ys["max"], color="k", lw=0.8)
    ax.set_ylabel("Headlines per day (bar = mean, line = min-max)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("The archive is not a consistent sample: volume per day by year (blue = stable cap window)")
    _save(fig, figd / "fig_q1_volume_regimes.png")

    # 2 category mix
    pc = cat_year[cat_year["year"] <= LAST_FULL_YEAR].pivot_table(index="year", columns="top_cat", values="n_total", aggfunc="sum").fillna(0)
    topc = pc.sum().sort_values(ascending=False).index[:7]
    pc2 = pc[topc].copy()
    pc2["other"] = pc.drop(columns=topc).sum(axis=1)
    pc2 = pc2.div(pc2.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.stackplot(pc2.index, pc2.T.to_numpy(), labels=pc2.columns)
    ax.axvline(first, color="k", ls="--", lw=1)
    ax.set_ylabel("Share of the year's headlines")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("Category mix of the archive by year (dashed = start of stable window)")
    ax.legend(fontsize=7, ncol=4, loc="lower left")
    _save(fig, figd / "fig_q1_category_mix.png")

    # 3 monthly small multiples
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, t in zip(axes.flatten(), TOPICS + ["covid"]):
        s = mt[f"s_{t}"]
        ax.plot(mt["ym"], s, color="tab:blue", alpha=0.35, lw=0.8)
        ax.plot(mt["ym"], s.rolling(12, min_periods=6).mean(), color="tab:blue", lw=2)
        ax.axvspan(mt["ym"].min(), shade_end, color="grey", alpha=0.18)
        ax.axvline(pd.Timestamp("2019-01-01"), color="k", ls=":", lw=0.8)
        ax.set_title(t)
        ax.set_ylabel("per 1,000 headlines")
    axes[0, 0].text(0.02, 0.92, "grey = thin/variable archive\n(not comparable)", transform=axes[0, 0].transAxes, fontsize=7, va="top")
    axes[0, 1].text(0.98, 0.92, "dotted = cap 700 -> 500/day", transform=axes[0, 1].transAxes, fontsize=7, va="top", ha="right")
    fig.suptitle("Monthly share of headlines by topic, with 12-month average")
    fig.tight_layout()
    _save(fig, figd / "fig_q1_trends_monthly.png")

    # 4 indexed annual shares (window)
    base_years = win_years[:2]
    fig, ax = plt.subplots(figsize=(10, 6))
    for t in TOPICS:
        b = shares[t].loc[base_years].mean()
        if b > 0:
            ax.plot(win_years, [100 * shares[t].loc[y] / b for y in win_years], marker="o", lw=2 if t in ISSUES else 1.2,
                    ls="-" if t in ISSUES else "--", label=t)
    ax.axhline(100, color="grey", ls=":")
    ax.axvline(2018.5, color="k", ls=":", lw=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(f"Annual share, index ({base_years[0]}-{base_years[-1]} average = 100)")
    ax.set_title("Problem topics vs cricket and Bollywood (stable window; dotted = 2019 cap change)")
    ax.legend(fontsize=8)
    _save(fig, figd / "fig_q1_issues_vs_entertainment.png")

    # 5 annual bars
    fig, ax = plt.subplots(figsize=(11, 5.5))
    wbar = 0.27
    x = np.arange(len(win_years))
    for i, t in enumerate(ISSUES):
        ax.bar(x + (i - 1) * wbar, [shares[t].loc[y] for y in win_years], wbar, label=t)
    ax.set_xticks(x)
    ax.set_xticklabels(win_years)
    ax.set_ylabel("Headlines per 1,000")
    ax.set_title("Annual share of headlines: air pollution, water crisis, farmer distress")
    ax.legend()
    _save(fig, figd / "fig_q1_annual_bars.png")

    # 6 composition adjusted
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, t in zip(axes, ISSUES):
        ax.plot(adj["year"], adj[f"raw_{t}"], marker="o", label="raw share")
        ax.plot(adj["year"], adj[f"adj_{t}"], marker="s", ls="--", label="category-mix adjusted")
        ax.set_title(t)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("per 1,000 headlines")
        ax.legend(fontsize=8)
    fig.suptitle("Is the trend just a change in category mix? Raw vs fixed-weight adjusted share")
    fig.tight_layout()
    _save(fig, figd / "fig_q1_composition_adjusted.png")

    # 7 STL
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for t, tr in stl_trend.items():
        b = tr.iloc[:12].mean()
        if b > 0:
            ax.plot(tr.index, 100 * tr / b, label=t, lw=2 if t in ISSUES else 1.2, ls="-" if t in ISSUES else "--")
    ax.axhline(100, color="grey", ls=":")
    ax.set_ylabel("STL trend (first 12 months = 100)")
    ax.set_title("Seasonally adjusted trend, stable window (STL, robust)")
    ax.legend(fontsize=8)
    _save(fig, figd / "fig_q1_stl_trend.png")

    # 8 burstiness
    fig, ax = plt.subplots(figsize=(9, 5))
    for t in TOPICS:
        g = bt[bt["topic"] == t]
        ax.plot(g["year"], g["top2_month_share"], marker="o", label=t, lw=2 if t in ISSUES else 1.2)
    ax.axhline(2 / 12, color="grey", ls=":")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Share of the year's headlines in its two busiest months")
    ax.set_title("Burstiness: episodic spikes vs sustained coverage (dotted = perfectly even)")
    ax.legend(fontsize=8)
    _save(fig, figd / "fig_q1_burstiness.png")

    # 9 cap break
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, r in capb.reset_index(drop=True).iterrows():
        if r["other_yoy_ratio_min"] is not None:
            ax.plot([i, i], [r["other_yoy_ratio_min"], r["other_yoy_ratio_max"]], color="lightgray", lw=10, solid_capstyle="round",
                    label="range of other year-on-year ratios" if i == 0 else None)
        ax.errorbar(i, r["ratio_2019_vs_2018"], yerr=[[max(r["ratio_2019_vs_2018"] - r["lo95"], 0)], [max(r["hi95"] - r["ratio_2019_vs_2018"], 0)]],
                    fmt="o", color="crimson", capsize=4, label="2019 / 2018 (95% CI)" if i == 0 else None)
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(capb)))
    ax.set_xticklabels(capb["topic"], rotation=20, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Share ratio")
    ax.set_title("Did the 2019 cap change (700 -> 500/day) move topic shares more than a normal year?")
    ax.legend(fontsize=8)
    _save(fig, figd / "fig_q1_cap_break.png")

    update_results("q1", res, out)
    print("Q1 done; stable window", win_years[0], "-", win_years[-1])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
