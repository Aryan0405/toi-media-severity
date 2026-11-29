"""Q3: did COVID crowd out other coverage after March 2020?

Primary measure: headlines per day, Mar-Jun 2020 vs the same calendar window in 2019 (and 2017-2019),
with a day-level bootstrap CI. Secondary: share of all headlines, share of non-COVID headlines,
month-by-month z-scores vs 2015-2019, and an expected-vs-actual check for pollution coverage given actual AQI.
Caveat: some drops are real-world (matches cancelled, roads emptied), not editorial displacement.
"""
import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats

from .config import ROOT, DATA_PROCESSED
from .utils import update_results
from . import panel as P
from .poisson import fit_poisson, prune_dummies

log = logging.getLogger(__name__)
SRC = "Source: Times of India headlines (Harvard Dataverse, doi 10.7910/DVN/DPQMQH); CPCB AQI via Kaggle"
TOPICS = ["air_pollution", "water_crisis", "farmer_distress", "cricket", "bollywood"]
POST = (pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"))
EVENTS = [(pd.Timestamp("2020-03-11"), "WHO declares pandemic"), (pd.Timestamp("2020-03-25"), "India lockdown begins")]


def _save(fig, path):
    fig.text(0.01, -0.02, SRC, fontsize=7, color="gray")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _window(d, years, months=(3, 4, 5, 6)):
    m = d["date"].dt.year.isin(years) & d["date"].dt.month.isin(months)
    return d[m]


def _boot_ratio(a, b, rng, n_boot=2000):
    """Ratio of mean(a)/mean(b) with day-level bootstrap CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ia = rng.integers(0, len(a), (n_boot, len(a)))
    ib = rng.integers(0, len(b), (n_boot, len(b)))
    ma, mb = a[ia].mean(1), b[ib].mean(1)
    ok = mb > 0
    r = ma[ok] / mb[ok]
    pt = a.mean() / b.mean() if b.mean() > 0 else np.nan
    if len(r) < 100:
        return pt, np.nan, np.nan
    return float(pt), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def _boot_share_ratio(a_top, a_tot, b_top, b_tot, rng, n_boot=2000):
    """Ratio of (topic share in window A) / (topic share in window B), resampling days within each window."""
    a_top, a_tot, b_top, b_tot = (np.asarray(x, float) for x in (a_top, a_tot, b_top, b_tot))
    ia = rng.integers(0, len(a_top), (n_boot, len(a_top)))
    ib = rng.integers(0, len(b_top), (n_boot, len(b_top)))
    sa = a_top[ia].sum(1) / a_tot[ia].sum(1)
    sb = b_top[ib].sum(1) / b_tot[ib].sum(1)
    ok = sb > 0
    pt = (a_top.sum() / a_tot.sum()) / (b_top.sum() / b_tot.sum()) if b_top.sum() > 0 else np.nan
    if ok.sum() < 100:
        return float(pt), np.nan, np.nan
    r = sa[ok] / sb[ok]
    return float(pt), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def _verdict(pt, lo, hi, min_effect=0.10):
    """A change is called only if the CI excludes 1 AND the point estimate moves at least `min_effect` (10%)."""
    if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(pt)):
        return "undetermined"
    if hi < 1:
        return "displaced (fewer)" if pt <= 1 - min_effect else "detectable but negligible decrease (<10%)"
    if lo > 1:
        return "gained (more)" if pt >= 1 + min_effect else "detectable but negligible increase (<10%)"
    return "no detectable change"


def main(proc_dir=None, out_dir=None, aqi_path=None):
    proc = Path(proc_dir) if proc_dir else DATA_PROCESSED
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    figd, tabd = out / "figures", out / "tables"
    figd.mkdir(parents=True, exist_ok=True)
    tabd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    res = {}

    d = pd.read_parquet(proc / "agg_daily.parquet")
    d["date"] = pd.to_datetime(d["date"])
    full = pd.DataFrame({"date": pd.date_range("2015-01-01", "2020-06-30", freq="D")})
    d = full.merge(d, on="date", how="left").fillna(0)   # days with no headlines count as zero
    d["n_noncovid"] = d["n_total"] - d["covid"]

    post = d[(d["date"] >= POST[0]) & (d["date"] <= POST[1])]
    bases = {"2019": _window(d, [2019]), "2017_2019": _window(d, [2017, 2018, 2019])}
    res["windows"] = {"post": [str(POST[0].date()), str(POST[1].date())], "baseline_2019_days": int(len(bases["2019"])),
                      "baseline_2017_2019_days": int(len(bases["2017_2019"])), "post_days": int(len(post))}

    # ---------- displacement table ----------
    rows = []
    for bname, base in bases.items():
        for tp in TOPICS + ["n_total"]:
            pt, lo, hi = _boot_ratio(post[tp], base[tp], rng)
            row = {"baseline": bname, "topic": tp, "per_day_post": float(post[tp].mean()), "per_day_base": float(base[tp].mean()),
                   "ratio_per_day": pt, "ratio_lo95": lo, "ratio_hi95": hi, "verdict": _verdict(pt, lo, hi)}
            if tp != "n_total":
                spt, slo, shi = _boot_share_ratio(post[tp], post["n_total"], base[tp], base["n_total"], rng)
                row.update({"share_per1000_post": float(1000 * post[tp].sum() / post["n_total"].sum()),
                            "share_per1000_base": float(1000 * base[tp].sum() / base["n_total"].sum()),
                            "share_ratio": spt, "share_ratio_lo95": slo, "share_ratio_hi95": shi,
                            "share_verdict": _verdict(spt, slo, shi),
                            "share_of_noncovid_per1000_post": float(1000 * post[tp].sum() / post["n_noncovid"].sum())})
            rows.append(row)
    disp = pd.DataFrame(rows)
    disp.to_csv(tabd / "q3_displacement.csv", index=False)
    res["displacement_note"] = ("Use ratio_per_day against the 2019 baseline (total daily volume was unchanged). Against 2017_2019 "
                                "total volume differs (see volume_stability), so read share_ratio instead.")
    res["displacement"] = disp.to_dict("records")
    res["covid"] = {"share_per1000_mean_mar_jun": float(1000 * post["covid"].sum() / post["n_total"].sum()),
                    "covid_headlines": float(post["covid"].sum()), "total_headlines_post": float(post["n_total"].sum())}
    w = pd.read_parquet(proc / "agg_weekly.parquet")
    w["week"] = pd.to_datetime(w["week"])
    w = w[w["week"] <= pd.Timestamp("2020-06-22")].copy()      # last week of June is partial
    w["covid_share"] = 1000 * w["covid"] / w["n_total"]
    pk = w.loc[w["covid_share"].idxmax()]
    res["covid"]["peak_week_start"] = str(pk["week"].date())
    res["covid"]["peak_week_share_per1000"] = float(pk["covid_share"])

    # ---------- volume stability (is the dataset a fixed-size daily feed?) ----------
    dd_ = d[d["n_total"] > 0].copy()
    dd_["year"] = dd_["date"].dt.year
    vs = dd_.groupby("year")["n_total"].agg(mean_per_day="mean", sd="std", min="min", max="max").reset_index()
    vs["cv"] = vs["sd"] / vs["mean_per_day"]
    mj = dd_[dd_["date"].dt.month.isin([3, 4, 5, 6])].groupby("year")["n_total"].mean().rename("mar_jun_mean_per_day")
    vs = vs.merge(mj.reset_index(), on="year", how="left")
    vs.to_csv(tabd / "q3_volume_stability.csv", index=False)
    res["volume_stability"] = {
        "by_year": vs.to_dict("records"),
        "interpretation": ("If daily headline volume barely varies within a year (low CV), the archive behaves like a roughly fixed-size daily "
                           "feed, so one topic gaining share must mechanically reduce others. Read displacement as relative "
                           "reallocation within a near-constant volume, not necessarily as editorial space being freed or taken.")}
    b19 = bases["2019"]
    gain = float(post["covid"].mean() - b19["covid"].mean())
    loss = {t: float(post[t].mean() - b19[t].mean()) for t in TOPICS}
    res["space_accounting_vs_2019"] = {
        "covid_headlines_per_day_gain": gain, "tracked_topic_change_per_day": loss,
        "tracked_topics_total_change_per_day": float(sum(loss.values())),
        "note": "tracked topics are only five; tags can overlap, so the sum is approximate. The rest of the change came from untracked news."}

    # ---------- z-scores vs 2015-2019 same month ----------
    m = pd.read_parquet(proc / "agg_monthly.parquet")
    m["ym"] = pd.to_datetime(m["ym"])
    m = m[m["n_total"] > 0].copy()
    zrows = []
    for tp in TOPICS:
        m[f"s_{tp}"] = 1000 * m[tp] / m["n_total"]
        for mo in (3, 4, 5, 6):
            hist = m[(m["ym"].dt.month == mo) & (m["ym"].dt.year.between(2015, 2019))][f"s_{tp}"]
            v = m[(m["ym"].dt.month == mo) & (m["ym"].dt.year == 2020)][f"s_{tp}"]
            if len(hist) >= 4 and len(v) == 1 and hist.std(ddof=1) > 0:
                z = (float(v.iloc[0]) - hist.mean()) / hist.std(ddof=1)
                zrows.append({"topic": tp, "month": mo, "hist_mean": float(hist.mean()), "hist_sd": float(hist.std(ddof=1)),
                              "value_2020": float(v.iloc[0]), "z": float(z), "flag": "below" if z < -2 else ("above" if z > 2 else "within")})
    z = pd.DataFrame(zrows)
    z.to_csv(tabd / "q3_zscores.csv", index=False)
    res["zscores"] = z.to_dict("records")
    res["zscores_note"] = "z uses only 5 historical values per month; treat |z| as a rough flag, especially when the historical SD is tiny"

    # ---------- top-category headline rate (no CI; monthly data) ----------
    mt = pd.read_parquet(proc / "agg_monthly_topcat.parquet")
    mt["ym"] = pd.to_datetime(mt["ym"])
    mt = mt[mt["ym"].dt.month.isin([3, 4, 5, 6])]
    days_in = lambda yrs: sum(((pd.Timestamp(f"{y}-06-30") - pd.Timestamp(f"{y}-03-01")).days + 1) for y in yrs)
    t20 = mt[mt["ym"].dt.year == 2020].groupby("top_cat")["n_total"].sum() / days_in([2020])
    t19 = mt[mt["ym"].dt.year == 2019].groupby("top_cat")["n_total"].sum() / days_in([2019])
    tc = pd.concat([t20.rename("per_day_2020"), t19.rename("per_day_2019")], axis=1).fillna(0)
    tc["ratio"] = np.where(tc["per_day_2019"] > 0, tc["per_day_2020"] / tc["per_day_2019"].where(tc["per_day_2019"] > 0), np.nan)
    tc = tc.sort_values("per_day_2019", ascending=False).reset_index()
    tc.to_csv(tabd / "q3_topcat_rates.csv", index=False)
    res["topcat_rates"] = tc.head(12).to_dict("records")

    # ---------- expected vs actual pollution coverage ----------
    ev = None
    try:
        mf = P.build_model_frame(proc, aqi_path).dropna(subset=["aqi_100"]).copy()
        mf["delhi_x_aqi"] = mf["aqi_100"] * (mf["aqi_city"] == "Delhi")
        tr = mf["date"] < POST[0]
        yv = mf["air_pollution"].to_numpy(float)
        off = np.log(mf["n_total"].to_numpy(float))
        X = P.design_matrix(mf, ["aqi_100", "delhi_x_aqi"], ["city", "moy", "dow"])
        keep, Xp = prune_dummies(X[tr.to_numpy()], yv[tr.to_numpy()])
        r = fit_poisson(Xp, yv[tr.to_numpy()][keep], off[tr.to_numpy()][keep], cluster=mf.loc[tr, "aqi_city"].to_numpy()[keep])
        cities_ok = set(mf.loc[tr, "aqi_city"].to_numpy()[keep])
        te = (~tr) & (mf["date"] <= POST[1]) & mf["aqi_city"].isin(cities_ok)
        Xte = X.loc[te, Xp.columns]
        mu = np.exp(np.clip(Xte.to_numpy() @ r["beta"] + off[te.to_numpy()], -30, 25))
        pe = mf.loc[te, ["date", "aqi_city", "air_pollution"]].copy()
        pe["expected"] = mu
        pe["grp"] = np.where(pe["aqi_city"] == "Delhi", "Delhi", "Other city desks")
        ev = {}
        for g, sub in pe.groupby("grp"):
            A, S = float(sub["air_pollution"].sum()), float(sub["expected"].sum())
            lo = stats.chi2.ppf(0.025, 2 * A) / 2 if A > 0 else 0.0
            hi = stats.chi2.ppf(0.975, 2 * (A + 1)) / 2
            ev[g] = {"actual": A, "expected": S, "ratio_actual_over_expected": A / S if S > 0 else None,
                     "ratio_ci95_poisson_actual_only": [lo / S, hi / S] if S > 0 else None}
        dl = mf[(mf["aqi_city"] == "Delhi") & (mf["date"] >= POST[0]) & (mf["date"] <= POST[1])]["AQI"].mean()
        d19 = mf[(mf["aqi_city"] == "Delhi") & (mf["date"] >= "2019-03-01") & (mf["date"] <= "2019-06-30")]["AQI"].mean()
        res["pollution_expected_vs_actual"] = {
            "method": "Poisson fit on data before 2020-03-01 (AQI, city FE, month-of-year FE, weekday FE, Delhi-specific AQI slope); predicted for Mar-Jun 2020 from realised AQI",
            "results": ev, "delhi_mean_aqi_mar_jun_2020": float(dl), "delhi_mean_aqi_mar_jun_2019": float(d19),
            "note": "interval reflects Poisson noise in actual counts only, not parameter uncertainty"}
    except Exception as e:
        log.warning("expected-vs-actual skipped: %s", e)
        res["pollution_expected_vs_actual"] = {"skipped": str(e)}

    # ================= figures =================
    # 1 weekly covid share + core topics
    wk = w[w["week"] >= pd.Timestamp("2019-10-01")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    a1.plot(wk["week"], wk["covid_share"], color="crimson")
    a1.set_ylabel("COVID headlines per 1,000")
    a1.set_title("Weekly share of headlines: COVID (top) and other topics (bottom)")
    for t in TOPICS:
        a2.plot(wk["week"], 1000 * wk[t] / wk["n_total"], label=t)
    a2.set_ylabel("Headlines per 1,000")
    a2.legend(fontsize=8, ncol=3)
    for dt, lab in EVENTS:
        for a in (a1, a2):
            a.axvline(dt, color="k", ls="--", lw=0.8)
        a1.text(dt, a1.get_ylim()[1] * 0.92, " " + lab, fontsize=7, rotation=90, va="top")
    _save(fig, figd / "fig_q3_weekly_covid_share.png")

    # 2 displacement bars (vs 2019)
    t19 = disp[disp["baseline"] == "2019"].sort_values("ratio_per_day")
    fig, ax = plt.subplots(figsize=(9, 5))
    ratio = t19["ratio_per_day"].to_numpy(float)
    lo = np.nan_to_num(ratio - t19["ratio_lo95"].to_numpy(float))
    hi = np.nan_to_num(t19["ratio_hi95"].to_numpy(float) - ratio)
    ax.bar(t19["topic"].str.replace("n_total", "ALL headlines"), ratio, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], capsize=4, color="tab:blue")
    ax.axhline(1, color="k", ls="--")
    ax.set_ylabel("Headlines per day, Mar-Jun 2020 / Mar-Jun 2019")
    ax.set_title("Displacement: change in daily headline volume by topic (95% bootstrap CI over days)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, figd / "fig_q3_displacement_bars.png")

    # 3 weekly indexed to same week 2019
    ww = pd.read_parquet(proc / "agg_weekly.parquet")
    ww["week"] = pd.to_datetime(ww["week"])
    ww = ww.set_index("week")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for t in TOPICS + ["n_total"]:
        s20 = ww.loc["2019-12-30":"2020-06-22", t]
        prev = ww[t].reindex(s20.index - pd.Timedelta(days=364)).to_numpy()
        idx = np.where(prev > 0, s20.to_numpy() / np.where(prev > 0, prev, 1) * 100, np.nan)
        ax.plot(s20.index, idx, label="ALL headlines" if t == "n_total" else t, lw=2.2 if t == "n_total" else 1.2, color="k" if t == "n_total" else None)
    ax.axhline(100, color="grey", ls="--")
    for dt, _ in EVENTS:
        ax.axvline(dt, color="k", ls=":", lw=0.8)
    ax.set_ylabel("Weekly headlines, index (same week of 2019 = 100)")
    ax.set_title("Weekly headline volume vs same week of 2019")
    ax.legend(fontsize=8, ncol=3)
    _save(fig, figd / "fig_q3_weekly_indexed.png")

    # 4 category mix
    wt = pd.read_parquet(proc / "agg_weekly_topcat.parquet")
    wt["week"] = pd.to_datetime(wt["week"])
    wt = wt[(wt["week"] >= "2019-10-01") & (wt["week"] <= "2020-06-22")]
    pv = wt.pivot_table(index="week", columns="top_cat", values="n_total", aggfunc="sum").fillna(0)
    top = pv.sum().sort_values(ascending=False).index[:6]
    pv2 = pv[top].copy()
    pv2["other"] = pv.drop(columns=top).sum(axis=1)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.stackplot(pv2.index, pv2.T.to_numpy(), labels=pv2.columns)
    cw = w.set_index("week")["covid"].reindex(pv2.index)
    ax.plot(pv2.index, cw, color="k", lw=2, label="COVID-tagged headlines")
    ax.set_ylabel("Headlines per week")
    ax.set_title("Who lost space? Weekly headlines by top-level category, with COVID-tagged headlines")
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    _save(fig, figd / "fig_q3_category_mix.png")

    # 5 expected vs actual pollution coverage
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if ev is not None:
        for g, col in [("Delhi", "crimson"), ("Other city desks", "tab:blue")]:
            sub = pe[pe["grp"] == g].groupby("date")[["air_pollution", "expected"]].sum().cumsum()
            ax.plot(sub.index, sub["air_pollution"], color=col, label=f"{g}: actual")
            ax.plot(sub.index, sub["expected"], color=col, ls="--", label=f"{g}: expected from AQI")
        ax.legend(fontsize=8)
        ax.set_ylabel("Cumulative pollution headlines since 1 Mar 2020")
    else:
        ax.text(0.5, 0.5, "skipped (see results.json)", ha="center")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_title("Did pollution coverage fall more than lower AQI explains?")
    _save(fig, figd / "fig_q3_pollution_expected_vs_actual.png")

    # 6 z-score chart
    fig, ax = plt.subplots(figsize=(9, 5))
    if len(z):
        pz = z.pivot(index="topic", columns="month", values="z")
        pz.plot(kind="bar", ax=ax)
        ax.axhline(2, color="grey", ls=":")
        ax.axhline(-2, color="grey", ls=":")
        ax.set_ylabel("z vs same month, 2015-2019")
        ax.legend(title="month", fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.set_title("2020 topic share vs 2015-2019 same-month history (|z|>2 is unusual)")
    _save(fig, figd / "fig_q3_zscores.png")

    update_results("q3", res, out)
    print("Q3 done")
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
