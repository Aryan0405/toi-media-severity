"""Q2: does pollution coverage track AQI by city, and is Delhi over-covered relative to equally polluted cities?

Attention measures
  A (supplement): air-pollution headlines in the city's own TOI supplement / all headlines in that supplement
  B (mentions):   air-pollution headlines that mention the city / all headlines that mention the city
Both are computed only on days with valid AQI, so severity and attention cover the same days.
"""
import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import ROOT, DATA_PROCESSED
from .utils import update_results
from . import panel as P
from .poisson import fit_poisson, prune_dummies, coef_ci, lincom

log = logging.getLogger(__name__)
SRC = "Source: Times of India headlines (Harvard Dataverse, doi 10.7910/DVN/DPQMQH); CPCB AQI via Kaggle"
DELHI = "Delhi"
GAP_RATIO = 0.67


def _foot(fig):
    fig.text(0.01, -0.02, SRC, fontsize=7, color="gray")


def _save(fig, path):
    _foot(fig)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _corr(d, x, y):
    d = d.dropna(subset=[x, y])
    n = len(d)
    if n < 4:
        return {"n": n}
    sp = stats.spearmanr(d[x], d[y])
    pe = stats.pearsonr(d[x], d[y])
    return {"n": n, "spearman_rho": float(sp[0]), "spearman_p": float(sp[1]),
            "pearson_r": float(pe[0]), "pearson_p": float(pe[1])}


def _city_model(cyi, pol, tot, exclude=None):
    d = cyi[cyi[tot] > 0]
    if exclude:
        d = d[d["aqi_city"] != exclude]
    X = pd.DataFrame({"const": 1.0, "log_aqi": np.log(d["mean_aqi"].to_numpy())}, index=d.index)
    return fit_poisson(X, d[pol], offset=np.log(d[tot].to_numpy()), cluster=d["aqi_city"])


def _predict(res, df, tot):
    b = res["beta"]
    return df[tot].to_numpy() * np.exp(b[0] + b[1] * np.log(df["mean_aqi"].to_numpy()))


def _boot_delhi(cyi, pol, tot, n_boot, rng, grid):
    d = cyi[cyi[tot] > 0]
    nd, dl = d[d["aqi_city"] != DELHI], d[d["aqi_city"] == DELHI]
    cities = nd["aqi_city"].unique()
    groups = {c: nd[nd["aqi_city"] == c] for c in cities}
    ratios, curves, fails = [], [], 0
    for _ in range(n_boot):
        pick = rng.choice(cities, size=len(cities), replace=True)
        bd = pd.concat([groups[c] for c in pick])
        try:
            X = pd.DataFrame({"const": 1.0, "log_aqi": np.log(bd["mean_aqi"].to_numpy())})
            r = fit_poisson(X, bd[pol].to_numpy(), offset=np.log(bd[tot].to_numpy()))
            pred = _predict(r, dl, tot).sum()
            if pred > 0 and r["converged"]:
                ratios.append(dl[pol].sum() / pred)
                curves.append(1000 * np.exp(r["beta"][0] + r["beta"][1] * np.log(grid)))
            else:
                fails += 1
        except Exception:
            fails += 1
    return np.array(ratios), (np.array(curves) if curves else None), fails


def _peer_ratio(ct, rate_col, rng, require_supp, n_boot):
    d = ct.dropna(subset=[rate_col])
    if require_supp:
        d = d[d["has_supp"]]
    dl = d[d["aqi_city"] == DELHI]
    if dl.empty:
        return {}
    delhi_aqi, delhi_rate = float(dl["mean_aqi"].iloc[0]), float(dl[rate_col].iloc[0])
    oth = d[d["aqi_city"] != DELHI]
    peers = oth[oth["mean_aqi"] >= 0.8 * delhi_aqi]
    rule = "AQI >= 0.8 x Delhi"
    if len(peers) < 3:
        peers = oth.iloc[np.argsort(np.abs(oth["mean_aqi"].to_numpy() - delhi_aqi))[:3]]
        rule = "3 cities closest in AQI to Delhi"
    if peers.empty:
        return {}
    vals = peers[rate_col].to_numpy()
    med = float(np.median(vals))
    boots = [delhi_rate / np.median(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n_boot)]
    boots = [b for b in boots if np.isfinite(b)]
    return {"peer_rule": rule, "peers": peers["aqi_city"].tolist(), "delhi_rate": delhi_rate,
            "peer_median_rate": med, "ratio": float(delhi_rate / med) if med > 0 else None,
            "ratio_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None,
            "note": "CI resamples peers only (Delhi's own sampling error is not included)"}


def _label_points(ax, xs, ys, labels, hi=None):
    """Greedy label placement: try offsets at growing distances and keep the first that overlaps no earlier label or marker.
    Labels placed far from their point get a thin leader line."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    xs, ys, labels = list(xs), list(ys), list(labels)
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    boxes = [(px - 6, py - 6, px + 6, py + 6) for px, py in pts]          # marker footprints (pixels)

    def overlap(b, c):
        w = min(b[2], c[2]) - max(b[0], c[0])
        h = min(b[3], c[3]) - max(b[1], c[1])
        return max(w, 0) * max(h, 0)

    cands = [(7, 6), (7, -13), (-7, 6), (-7, -13)]
    for r in (18, 30, 44, 60):
        for ang in range(0, 360, 30):
            cands.append((r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang))))
    order = sorted(range(len(xs)), key=lambda i: (-ys[i], xs[i]))
    for i in order:
        best = None                                  # (annotation, box, cost)
        for dx, dy in cands:
            far = abs(dx) > 20 or abs(dy) > 20
            a = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                            ha="left" if dx > 3 else ("right" if dx < -3 else "center"), va="center" if far else "baseline",
                            color="crimson" if labels[i] == hi else "black", fontweight="bold" if labels[i] == hi else None,
                            arrowprops=dict(arrowstyle="-", color="gray", lw=0.5) if far else None)
            bb = a.get_window_extent(rend)
            box = (bb.x0, bb.y0, bb.x1, bb.y1)
            cost = sum(overlap(box, c) for c in boxes)
            if best is None or cost < best[2]:
                if best is not None:
                    best[0].remove()
                best = (a, box, cost)
            else:
                a.remove()
            if cost == 0:
                break
        boxes.append(best[1])


def main(proc_dir=None, out_dir=None, aqi_path=None, n_boot=500):
    proc = Path(proc_dir) if proc_dir else DATA_PROCESSED
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    figd, tabd = out / "figures", out / "tables"
    figd.mkdir(parents=True, exist_ok=True)
    tabd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    res = {}

    aqi = P.read_aqi(aqi_path)
    qual = P.aqi_quality(aqi)
    qual.to_csv(tabd / "q2_aqi_quality.csv", index=False)
    susp = set(qual.loc[qual["suspect"], "aqi_city"])
    res["aqi_quality"] = {
        "rule": f"AQI capped at {P.AQI_CAP} (CPCB scale maximum); a city is excluded from the primary analysis if more than "
                f"{int(P.SUSPECT_SHARE_OVER_CAP * 100)}% of its valid days exceed {P.AQI_CAP} before capping",
        "suspect_cities": sorted(susp),
        "table": qual.round(3).to_dict("records")}
    if susp:
        print("AQI data-quality exclusions:", sorted(susp))
    dc = pd.read_parquet(proc / "agg_daily_city.parquet")
    dc["date"] = pd.to_datetime(dc["date"])
    md = pd.read_parquet(proc / "agg_city_mentions_daily.parquet")
    md["date"] = pd.to_datetime(md["date"])
    cmap = pd.read_csv(proc / "city_supplement_map.csv").fillna("")
    cmap["has_city_supplement"] = cmap["has_city_supplement"].astype(str).str.lower().isin(["true", "1"])
    has_supp = set(cmap.loc[cmap["has_city_supplement"], "aqi_city"])
    if DELHI not in has_supp:
        raise RuntimeError("Delhi has no resolved TOI supplement")
    if DELHI not in set(aqi["aqi_city"]):
        raise RuntimeError("Delhi not in AQI data")

    # ---------- mapping table ----------
    av = aqi.dropna(subset=["AQI"])
    cover = av.groupby("aqi_city").agg(n_aqi_days=("AQI", "size"), aqi_first=("date", "min"), aqi_last=("date", "max")).reset_index()
    mp = cmap.merge(cover, on="aqi_city", how="outer")
    mp["has_aqi"] = mp["n_aqi_days"].notna()
    mp.to_csv(tabd / "city_mapping.csv", index=False)
    print(mp[["aqi_city", "resolved_slugs", "has_city_supplement", "n_aqi_days"]].to_string(index=False))
    res["mapping"] = {"cities_with_supplement": sorted(has_supp),
                      "aqi_cities_without_supplement": sorted(set(av["aqi_city"]) - has_supp)}

    # ---------- AQI-valid days with attention counts ----------
    days = av[["aqi_city", "date", "AQI"]].merge(
        dc[["aqi_city", "date", "n_total", "air_pollution"]].rename(columns={"n_total": "A_tot", "air_pollution": "A_pol"}),
        on=["aqi_city", "date"], how="left").merge(
        md.rename(columns={"n_mentions": "B_men", "n_pollution_mentions": "B_pol"}),
        on=["aqi_city", "date"], how="left")
    for c in ["A_tot", "A_pol", "B_men", "B_pol"]:
        days[c] = days[c].fillna(0)
    days["year"] = days["date"].dt.year

    cy = (days.groupby(["aqi_city", "year"])
          .agg(n_days=("AQI", "size"), mean_aqi=("AQI", "mean"), poor_share=("AQI", lambda s: float((s > 200).mean())),
               A_tot=("A_tot", "sum"), A_pol=("A_pol", "sum"), B_men=("B_men", "sum"), B_pol=("B_pol", "sum"))
          .reset_index())
    cy["included"] = cy["n_days"] >= np.where(cy["year"] == 2020, 90, 150)
    cy[~cy["included"]].to_csv(tabd / "q2_excluded_city_years.csv", index=False)
    cyi = cy[cy["included"]].copy()
    cyi["shareA"] = np.where(cyi["A_tot"] > 0, 1000 * cyi["A_pol"] / cyi["A_tot"].where(cyi["A_tot"] > 0), np.nan)
    cyi["suspect_aqi"] = cyi["aqi_city"].isin(susp)
    cyi.to_csv(tabd / "q2_city_year_panel.csv", index=False)
    cyi_all = cyi.copy()
    cyi = cyi[~cyi["suspect_aqi"]].copy()          # primary analysis excludes cities with implausible AQI

    def _city_table(df):
        t = (df.groupby("aqi_city")
             .agg(n_city_years=("year", "size"), mean_aqi=("mean_aqi", "mean"), poor_share=("poor_share", "mean"),
                  A_tot=("A_tot", "sum"), A_pol=("A_pol", "sum"), B_men=("B_men", "sum"), B_pol=("B_pol", "sum"))
             .reset_index())
        t["has_supp"] = t["aqi_city"].isin(has_supp)
        t["shareA_per1000"] = np.where(t["A_tot"] > 0, 1000 * t["A_pol"] / t["A_tot"].where(t["A_tot"] > 0), np.nan)
        t["rateB_per1000"] = np.where(t["B_men"] > 0, 1000 * t["B_pol"] / t["B_men"].where(t["B_men"] > 0), np.nan)
        return t

    ct_all = _city_table(cyi_all)
    ct = _city_table(cyi)
    if DELHI not in set(ct["aqi_city"]):
        raise RuntimeError("Delhi has no included city-years (need >=150 valid AQI days in a year)")
    res["n_cities_included"] = int(len(ct))

    # ---------- cross-city correlations ----------
    A = ct[ct["has_supp"] & (ct["A_tot"] > 0)]
    B = ct[ct["B_men"] > 0]
    res["cross_city"] = {
        "A_all": _corr(A, "mean_aqi", "shareA_per1000"),
        "A_excl_delhi": _corr(A[A["aqi_city"] != DELHI], "mean_aqi", "shareA_per1000"),
        "B_all": _corr(B, "mean_aqi", "rateB_per1000"),
        "B_excl_delhi": _corr(B[B["aqi_city"] != DELHI], "mean_aqi", "rateB_per1000"),
        "A_vs_poor_share": _corr(A, "poor_share", "shareA_per1000"),
        "note": "n is the number of cities (small); treat as fragile",
    }
    A_s = ct_all[ct_all["has_supp"] & (ct_all["A_tot"] > 0)]
    B_s = ct_all[ct_all["B_men"] > 0]
    res["cross_city_sensitivity_incl_suspect"] = {
        "suspect_cities_included": sorted(susp),
        "A_all": _corr(A_s, "mean_aqi", "shareA_per1000"), "B_all": _corr(B_s, "mean_aqi", "rateB_per1000")}

    # ---------- Poisson count models (non-Delhi fit -> predict everyone) ----------
    grid = np.linspace(max(float(ct["mean_aqi"].min()) * 0.9, 1), float(ct["mean_aqi"].max()) * 1.05, 60)
    models = {}
    for tag, pol, tot in [("A", "A_pol", "A_tot"), ("B", "B_pol", "B_men")]:
        r = _city_model(cyi, pol, tot, exclude=DELHI)
        dl = cyi[(cyi["aqi_city"] == DELHI) & (cyi[tot] > 0)]
        pred_d = _predict(r, dl, tot).sum()
        ratios, curves, fails = _boot_delhi(cyi, pol, tot, n_boot, rng, grid)
        models[tag] = {"fit": r, "curves": curves}
        res[f"delhi_excess_{tag}"] = {
            "model": "Poisson, log(mean_aqi) with log(exposure) offset, fit on non-Delhi city-years",
            "aqi_elasticity": coef_ci(r, "log_aqi")["beta"],
            "aqi_elasticity_ci95": [coef_ci(r, "log_aqi")["beta"] - 1.96 * coef_ci(r, "log_aqi")["se"],
                                    coef_ci(r, "log_aqi")["beta"] + 1.96 * coef_ci(r, "log_aqi")["se"]],
            "overdispersion": r["dispersion"], "converged": bool(r["converged"]),
            "delhi_actual": float(dl[pol].sum()), "delhi_predicted": float(pred_d),
            "ratio_actual_over_predicted": float(dl[pol].sum() / pred_d) if pred_d > 0 else None,
            "ratio_ci95_bootstrap": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))] if len(ratios) > 20 else None,
            "bootstrap_failed": int(fails), "bootstrap_ok": int(len(ratios)),
        }
    for tag, pol, tot in [("A", "A_pol", "A_tot"), ("B", "B_pol", "B_men")]:
        dl = cyi[(cyi["aqi_city"] == DELHI) & (cyi[tot] > 0)]
        loo = {}
        for c in sorted(cyi.loc[(cyi[tot] > 0) & (cyi["aqi_city"] != DELHI), "aqi_city"].unique()):
            try:
                rr = _city_model(cyi[cyi["aqi_city"] != c], pol, tot, exclude=DELHI)
                pr = _predict(rr, dl, tot).sum()
                if pr > 0:
                    loo[c] = float(dl[pol].sum() / pr)
            except Exception:
                pass
        if loo:
            res[f"delhi_excess_{tag}"]["leave_one_city_out"] = {
                "min": min(loo.values()), "max": max(loo.values()),
                "most_influential_city": max(loo, key=lambda k: abs(np.log(loo[k]) - np.log(res[f'delhi_excess_{tag}']['ratio_actual_over_predicted'] or 1))),
                "by_city": loo}
    res["delhi_vs_peers_A"] = _peer_ratio(ct, "shareA_per1000", rng, True, 2000)
    res["delhi_vs_peers_B"] = _peer_ratio(ct, "rateB_per1000", rng, False, 2000)
    res["delhi_vs_peers_A_excl_gurugram"] = _peer_ratio(ct[ct["aqi_city"] != "Gurugram"], "shareA_per1000", rng, True, 2000)
    g_, d_ = ct[ct["aqi_city"] == "Gurugram"], ct[ct["aqi_city"] == DELHI]
    if len(g_) and len(d_):
        res["delhi_vs_gurugram_A"] = {"delhi_per1000": float(d_["shareA_per1000"].iloc[0]),
                                      "gurugram_per1000": float(g_["shareA_per1000"].iloc[0]),
                                      "note": "Gurugram is in the Delhi NCR; similar coverage suggests a regional rather than a Delhi-only effect"}

    # ---------- per-city expected vs actual, neglect flag ----------
    ctf = ct_all.copy()
    ctf["suspect_aqi"] = ctf["aqi_city"].isin(susp)
    for tag, pol, tot in [("A", "A_pol", "A_tot"), ("B", "B_pol", "B_men")]:
        d = cyi_all[cyi_all[tot] > 0].copy()
        d["pred"] = _predict(models[tag]["fit"], d, tot)
        g = d.groupby("aqi_city").agg(act=(pol, "sum"), pred=("pred", "sum")).reset_index()
        g[f"ratio{tag}"] = np.where(g["pred"] > 0, g["act"] / g["pred"].where(g["pred"] > 0), np.nan)
        ctf = ctf.merge(g[["aqi_city", f"ratio{tag}"]], on="aqi_city", how="left")
    hi_cut = float(ct["mean_aqi"].quantile(2 / 3))      # 'high AQI' = top third of non-excluded cities

    def flag(r):
        if r["suspect_aqi"]:
            return "excluded (AQI data quality)"
        if r["aqi_city"] == DELHI:
            return "reference (see delhi_excess)"
        if r["n_city_years"] < 3:
            return "unclear (fewer than 3 city-years)"
        hi = r["mean_aqi"] >= hi_cut
        if r["has_supp"]:
            ok = pd.notna(r["ratioA"]) and pd.notna(r["ratioB"])
            if ok and r["ratioA"] < GAP_RATIO and r["ratioB"] < GAP_RATIO and hi:
                return "coverage gap (below expected on both measures, high AQI)"
            if ok and r["ratioA"] > 1 / GAP_RATIO and r["ratioB"] > 1 / GAP_RATIO:
                return "coverage surplus (above expected on both measures)"
            return "not flagged"
        if r["B_men"] < 10:
            return "near-silence: fewer than 10 TOI headlines mention it (high AQI)" if hi else "not flagged (no city desk, few mentions)"
        if pd.notna(r["ratioB"]) and r["ratioB"] < GAP_RATIO and hi:
            return "unclear (no TOI city desk; low on mention measure only)"
        return "not flagged (no city desk)"

    ctf["flag"] = ctf.apply(flag, axis=1)
    res["high_aqi_cutoff"] = hi_cut

    # ---------- sensitivity to the pollution tag definition ----------
    tag_sens = {}
    for variant in ["air_pollution_strict", "pollution_broad"]:
        if variant not in dc.columns:
            continue
        dv = av[["aqi_city", "date", "AQI"]].merge(
            dc[["aqi_city", "date", "n_total", variant]].rename(columns={"n_total": "A_tot", variant: "A_pol"}),
            on=["aqi_city", "date"], how="left")
        dv[["A_tot", "A_pol"]] = dv[["A_tot", "A_pol"]].fillna(0)
        dv["year"] = dv["date"].dt.year
        cyv = (dv.groupby(["aqi_city", "year"])
               .agg(n_days=("AQI", "size"), mean_aqi=("AQI", "mean"), A_tot=("A_tot", "sum"), A_pol=("A_pol", "sum")).reset_index())
        cyv = cyv[(cyv["n_days"] >= np.where(cyv["year"] == 2020, 90, 150)) & ~cyv["aqi_city"].isin(susp) & cyv["aqi_city"].isin(has_supp)]
        ctv = cyv.groupby("aqi_city").agg(mean_aqi=("mean_aqi", "mean"), A_tot=("A_tot", "sum"), A_pol=("A_pol", "sum")).reset_index()
        ctv = ctv[ctv["A_tot"] > 0].copy()
        ctv["shareA"] = 1000 * ctv["A_pol"] / ctv["A_tot"]
        entry = {"cross_city_A": _corr(ctv, "mean_aqi", "shareA")}
        try:
            rv_ = _city_model(cyv, "A_pol", "A_tot", exclude=DELHI)
            dlv = cyv[(cyv["aqi_city"] == DELHI) & (cyv["A_tot"] > 0)]
            prv = _predict(rv_, dlv, "A_tot").sum()
            entry["delhi_ratio_actual_over_predicted"] = float(dlv["A_pol"].sum() / prv) if prv > 0 else None
        except Exception as e:
            entry["error"] = str(e)
        tag_sens[variant] = entry
    res["tag_sensitivity"] = tag_sens

    # ---------- daily panel ----------
    mf = P.build_model_frame(proc, aqi_path)
    m1 = mf.dropna(subset=["aqi_100"]).copy()
    m1["delhi_x_aqi"] = m1["aqi_100"] * (m1["aqi_city"] == DELHI)
    m1["log_aqi"] = np.log(np.clip(m1["aqi_100"] * 100.0, 1.0, None))
    yv, off = m1["air_pollution"].to_numpy(float), np.log(m1["n_total"].to_numpy(float))

    def pooled(fe, num):
        X = P.design_matrix(m1, num, fe)
        keep, Xp = prune_dummies(X, yv)
        return fit_poisson(Xp, yv[keep], off[keep], cluster=m1["aqi_city"].to_numpy()[keep]), keep

    fe_used = ["city", "ym", "dow"]
    try:
        r0, _ = pooled(fe_used, ["aqi_100"])
        r1, _ = pooled(fe_used, ["aqi_100", "delhi_x_aqi"])
        if not (r0["converged"] and r1["converged"]):
            raise RuntimeError("no convergence")
    except Exception as e:
        log.warning("daily panel fallback to year FE: %s", e)
        fe_used = ["city", "year", "dow"]
        r0, _ = pooled(fe_used, ["aqi_100"])
        r1, _ = pooled(fe_used, ["aqi_100", "delhi_x_aqi"])
    r0e, _ = pooled(fe_used, ["log_aqi"])
    res["daily_panel"] = {
        "elasticity_pooled": coef_ci(r0e, "log_aqi"),
        "elasticity_note": "beta = % change in daily pollution coverage per 1% change in 3-day mean AQI; comparable across cities, unlike IRR per +100 AQI",
        "fixed_effects": fe_used, "n_obs": int(r0["n"]), "n_cities": int(m1["aqi_city"].nunique()),
        "n_pollution_headlines": float(yv.sum()), "regressor": "3-day trailing mean AQI / 100",
        "irr_per_100_aqi_pooled": coef_ci(r0, "aqi_100"),
        "irr_per_100_aqi_non_delhi": coef_ci(r1, "aqi_100"),
        "irr_per_100_aqi_delhi": lincom(r1, {"aqi_100": 1, "delhi_x_aqi": 1}),
        "delhi_interaction": coef_ci(r1, "delhi_x_aqi"),
        "dispersion_pooled": r0["dispersion"], "converged": bool(r0["converged"] and r1["converged"]),
        "note": "cluster-robust SE by city with ~20 clusters: CIs are approximate",
    }

    # city-by-city IRR
    rows = []
    for city, g in m1.groupby("aqi_city"):
        ev = float(g["air_pollution"].sum())
        if ev < 20 or len(g) < 200:
            rows.append({"aqi_city": city, "n_days": len(g), "events": ev, "skipped": "too few events or days"})
            continue
        try:
            X = P.design_matrix(g, ["aqi_100"], ["year", "dow"])
            yy = g["air_pollution"].to_numpy(float)
            keep, Xp = prune_dummies(X, yy)
            r = fit_poisson(Xp, yy[keep], np.log(g["n_total"].to_numpy(float))[keep])
            ci = coef_ci(r, "aqi_100")
            Xe = P.design_matrix(g, ["log_aqi"], ["year", "dow"])
            ke, Xep = prune_dummies(Xe, yy)
            re_ = fit_poisson(Xep, yy[ke], np.log(g["n_total"].to_numpy(float))[ke])
            ce = coef_ci(re_, "log_aqi")
            rows.append({"aqi_city": city, "n_days": int(r["n"]), "events": ev, "mean_aqi": float(g["AQI"].mean()),
                         "irr_per_100": ci["irr"], "irr_lo": ci["irr_lo"], "irr_hi": ci["irr_hi"], "p": ci["p"],
                         "elasticity": ce["beta"], "elast_lo": ce["beta"] - 1.96 * ce["se"], "elast_hi": ce["beta"] + 1.96 * ce["se"],
                         "skipped": ""})
        except Exception as e:
            rows.append({"aqi_city": city, "n_days": len(g), "events": ev, "skipped": f"fit failed: {e}"})
    irr = pd.DataFrame(rows)
    irr.to_csv(tabd / "q2_city_irr.csv", index=False)
    keep_cols = ["aqi_city", "irr_per_100", "elasticity"]
    ctf = ctf.merge(irr[[c for c in keep_cols if c in irr.columns]], on="aqi_city", how="left")
    ctf.to_csv(tabd / "q2_neglected_cities.csv", index=False)
    res["neglect_flags"] = ctf[["aqi_city", "mean_aqi", "ratioA", "ratioB", "n_city_years", "B_men", "flag"]].to_dict("records")

    # Delhi lag response
    lagc = [f"lag{L}" for L in range(8)]
    dd = mf[mf["aqi_city"] == DELHI].dropna(subset=lagc).copy()
    Xd = P.design_matrix(dd, lagc, ["year", "moy", "dow"])
    yd = dd["air_pollution"].to_numpy(float)
    kd, Xdp = prune_dummies(Xd, yd)
    rl = fit_poisson(Xdp, yd[kd], np.log(dd["n_total"].to_numpy(float))[kd], cluster=dd["ym"].to_numpy()[kd])
    lag_tab = pd.DataFrame([{"lag_days": L, **coef_ci(rl, f"lag{L}")} for L in range(8)])
    lag_tab.to_csv(tabd / "q2_delhi_lags.csv", index=False)
    res["delhi_lags"] = {"cumulative_irr_lags0_7_per_100_aqi": lincom(rl, {c: 1 for c in lagc}),
                         "same_day_irr": coef_ci(rl, "lag0"), "n_days": int(rl["n"]),
                         "note": "lags are highly collinear; read the cumulative effect, not single lags"}

    # AQI band response (Delhi vs other supplement cities)
    bd = mf.dropna(subset=["AQI"]).copy()
    bd["band"] = pd.cut(bd["AQI"], bins=P.BAND_BINS, labels=P.BAND_LABELS)
    bd["grp"] = np.where(bd["aqi_city"] == DELHI, "Delhi", "Other supplement cities")
    bt = (bd.groupby(["band", "grp"], observed=True).agg(pol=("air_pollution", "sum"), tot=("n_total", "sum"), days=("AQI", "size")).reset_index())
    bt["rate"] = np.where(bt["tot"] > 0, 1000 * bt["pol"] / bt["tot"].where(bt["tot"] > 0), np.nan)
    bt["lo"] = np.where(bt["tot"] > 0, 1000 * stats.chi2.ppf(0.025, 2 * bt["pol"].clip(lower=0).to_numpy()) / 2 / bt["tot"].where(bt["tot"] > 0), np.nan)
    bt["hi"] = np.where(bt["tot"] > 0, 1000 * stats.chi2.ppf(0.975, 2 * (bt["pol"].to_numpy() + 1)) / 2 / bt["tot"].where(bt["tot"] > 0), np.nan)
    bt.loc[bt["pol"] == 0, "lo"] = 0.0
    bt.to_csv(tabd / "q2_band_response.csv", index=False)
    within = []
    for b, g in bt.groupby("band", observed=True):
        a, o = g[g["grp"] == "Delhi"], g[g["grp"] != "Delhi"]
        if len(a) and len(o) and a["pol"].iloc[0] > 0 and o["pol"].iloc[0] > 0:
            ratio = a["rate"].iloc[0] / o["rate"].iloc[0]
            se = np.sqrt(1 / a["pol"].iloc[0] + 1 / o["pol"].iloc[0])
            within.append({"band": str(b), "delhi_rate": float(a["rate"].iloc[0]), "other_rate": float(o["rate"].iloc[0]),
                           "ratio": float(ratio), "ratio_ci95": [float(ratio * np.exp(-1.96 * se)), float(ratio * np.exp(1.96 * se))],
                           "delhi_events": float(a["pol"].iloc[0]), "other_events": float(o["pol"].iloc[0])})
    res["within_band_delhi_vs_others"] = within

    # Delhi monthly series
    dm = mf[mf["aqi_city"] == DELHI].copy()
    dm["m"] = dm["date"].dt.to_period("M").dt.start_time
    dmm = dm.groupby("m").agg(aqi=("AQI", "mean"), aqi_days=("AQI", "count"), pol=("air_pollution", "sum"), tot=("n_total", "sum")).reset_index()
    dmm = dmm[(dmm["aqi_days"] >= 15) & (dmm["tot"] > 0)].copy()
    dmm["share"] = 1000 * dmm["pol"] / dmm["tot"]
    dmm = dmm.set_index("m").asfreq("MS")
    mon = {}
    for L in (-1, 0, 1):
        z = pd.concat([dmm["aqi"], dmm["share"].shift(-L)], axis=1).dropna()
        if len(z) > 5:
            s = stats.spearmanr(z.iloc[:, 0], z.iloc[:, 1])
            mon[f"lag{L}"] = {"n_months": int(len(z)), "spearman_rho": float(s[0]), "p": float(s[1])}
    res["delhi_monthly"] = mon

    # ================= figures =================
    # 1 scatter A
    fig, ax = plt.subplots(figsize=(8.5, 6))
    oth = A[A["aqi_city"] != DELHI]
    ax.scatter(oth["mean_aqi"], oth["shareA_per1000"], s=45, color="tab:blue", label="Other cities")
    dA = A[A["aqi_city"] == DELHI]
    ax.scatter(dA["mean_aqi"], dA["shareA_per1000"], s=90, color="crimson", label="Delhi", zorder=5)
    if models["A"]["curves"] is not None:
        c = models["A"]["curves"]
        ax.fill_between(grid, np.percentile(c, 2.5, axis=0), np.percentile(c, 97.5, axis=0), color="tab:blue", alpha=0.15)
        b = models["A"]["fit"]["beta"]
        ax.plot(grid, 1000 * np.exp(b[0] + b[1] * np.log(grid)), color="tab:blue", lw=1.5, label="Fit excluding Delhi (95% bootstrap band)")
    _label_points(ax, A["mean_aqi"], A["shareA_per1000"], A["aqi_city"], hi=DELHI)
    cc = res["cross_city"]["A_all"]
    ax.set_title(f"Pollution coverage vs mean AQI (city supplements)  |  Spearman rho={cc.get('spearman_rho', float('nan')):.2f}, n={cc.get('n')} cities")
    ax.set_xlabel("Mean AQI, 2015-2020 (CPCB)")
    ax.set_ylabel("Air-pollution headlines per 1,000 supplement headlines")
    ax.legend(fontsize=8, loc="upper left")
    if susp:
        ax.text(0.99, 0.02, "Excluded (implausible AQI): " + ", ".join(sorted(susp)), transform=ax.transAxes,
                ha="right", fontsize=7, color="gray")
    _save(fig, figd / "fig_q2_scatter_city.png")

    # 2 scatter B
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for _, r in B.iterrows():
        col = "crimson" if r["aqi_city"] == DELHI else ("tab:blue" if r["has_supp"] else "tab:orange")
        ax.scatter(r["mean_aqi"], max(r["rateB_per1000"], 0.05), s=90 if r["aqi_city"] == DELHI else 45, color=col,
                   marker="o" if r["has_supp"] else "^", zorder=5 if r["aqi_city"] == DELHI else 3)
    _label_points(ax, B["mean_aqi"], B["rateB_per1000"].clip(lower=0.05), B["aqi_city"], hi=DELHI)
    if models["B"]["curves"] is not None:
        b = models["B"]["fit"]["beta"]
        ax.plot(grid, 1000 * np.exp(b[0] + b[1] * np.log(grid)), color="tab:blue", lw=1.2)
    ax.set_yscale("log")
    cb = res["cross_city"]["B_all"]
    ax.set_title(f"Pollution share of city mentions vs mean AQI  |  Spearman rho={cb.get('spearman_rho', float('nan')):.2f}, n={cb.get('n')}")
    ax.set_xlabel("Mean AQI, 2015-2020 (CPCB)")
    ax.set_ylabel("Pollution headlines per 1,000 headlines mentioning the city (log)")
    ax.text(0.02, 0.02, "circles = has TOI city desk, triangles = no city desk", transform=ax.transAxes, fontsize=8)
    _save(fig, figd / "fig_q2_scatter_mentions.png")

    # 3 city-year panel
    fig, ax = plt.subplots(figsize=(8.5, 6))
    pc = cyi[(cyi["A_tot"] > 0)]
    for city, g in pc.groupby("aqi_city"):
        ax.scatter(g["mean_aqi"], g["shareA"], s=70 if city == DELHI else 22, color="crimson" if city == DELHI else None,
                   alpha=0.9 if city == DELHI else 0.6, label=city if city == DELHI else None, zorder=5 if city == DELHI else 2)
    ax.set_title("City-year panel: coverage vs that year's mean AQI (Delhi in red)")
    ax.set_xlabel("Mean AQI in the city-year")
    ax.set_ylabel("Air-pollution headlines per 1,000 supplement headlines")
    ax.legend(fontsize=8)
    _save(fig, figd / "fig_q2_panel_city_year.png")

    # 4 Delhi monthly
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(dmm.index, dmm["aqi"], color="tab:red")
    a1.set_ylabel("Delhi monthly mean AQI")
    a2.plot(dmm.index, dmm["share"], color="tab:blue")
    a2.set_ylabel("Pollution headlines per 1,000\n(Delhi supplement)")
    for y in range(2015, 2021):
        for a in (a1, a2):
            a.axvspan(pd.Timestamp(f"{y}-10-15"), pd.Timestamp(f"{y}-11-30"), color="grey", alpha=0.12)
    r0m = mon.get("lag0", {})
    a1.set_title(f"Delhi: AQI vs pollution coverage by month (shaded = Oct 15-Nov 30)  |  Spearman rho={r0m.get('spearman_rho', float('nan')):.2f}")
    _save(fig, figd / "fig_q2_delhi_monthly.png")

    # 5 attention per AQI
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    ra = A.assign(v=A["shareA_per1000"] / A["mean_aqi"]).sort_values("v")
    a1.barh(ra["aqi_city"], ra["v"], color=["crimson" if c == DELHI else "tab:blue" for c in ra["aqi_city"]])
    a1.set_title("Measure A: coverage per AQI point (city desks)")
    a1.set_xlabel("pollution headlines per 1,000 / mean AQI")
    rb = B.assign(v=B["rateB_per1000"] / B["mean_aqi"]).sort_values("v")
    a2.barh(rb["aqi_city"], rb["v"], color=["crimson" if c == DELHI else ("tab:blue" if s else "tab:orange") for c, s in zip(rb["aqi_city"], rb["has_supp"])])
    a2.set_title("Measure B: mention-based (orange = no city desk)")
    a2.set_xlabel("pollution headlines per 1,000 mentions / mean AQI")
    fig.tight_layout()
    _save(fig, figd / "fig_q2_attention_per_aqi.png")

    # 6 forest (elasticity: comparable across cities with different baseline AQI)
    fi = irr.dropna(subset=["elasticity"]).sort_values("elasticity") if "elasticity" in irr else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * max(len(fi), 3) + 1.5)))
    if len(fi):
        yy = np.arange(len(fi))
        ax.errorbar(fi["elasticity"], yy, xerr=[fi["elasticity"] - fi["elast_lo"], fi["elast_hi"] - fi["elasticity"]], fmt="o", color="tab:blue", ecolor="gray", capsize=2)
        ax.set_yticks(yy)
        ax.set_yticklabels(fi["aqi_city"])
        ax.axvline(0, color="k", ls="--", lw=1)
        pe_ = res["daily_panel"]["elasticity_pooled"]["beta"]
        ax.axvline(pe_, color="tab:green", ls=":", lw=1.2, label=f"pooled elasticity {pe_:.2f}")
        ax.legend(fontsize=8)
    ax.set_title("Daily response of pollution coverage to AQI, by city (elasticity, 95% CI)")
    ax.set_xlabel("% change in coverage per 1% change in AQI (0 = no response)")
    _save(fig, figd / "fig_q2_city_irr_forest.png")

    # 7 lag response
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(lag_tab["lag_days"], lag_tab["irr"], yerr=[lag_tab["irr"] - lag_tab["irr_lo"], lag_tab["irr_hi"] - lag_tab["irr"]], fmt="o-", capsize=3)
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xlabel("AQI lag (days before the headline)")
    ax.set_ylabel("IRR per +100 AQI")
    ax.set_title("Delhi: coverage response to AQI by lag (distributed-lag Poisson)")
    _save(fig, figd / "fig_q2_delhi_lag_response.png")

    # 8 band response
    fig, ax = plt.subplots(figsize=(10, 5.5))
    w = 0.38
    xs = np.arange(len(P.BAND_LABELS))
    for j, (grp, col) in enumerate([("Delhi", "crimson"), ("Other supplement cities", "tab:blue")]):
        g = bt[bt["grp"] == grp].set_index("band").reindex(P.BAND_LABELS)
        v = g["rate"].to_numpy(float)
        lo = np.nan_to_num(v - g["lo"].to_numpy(float))
        hi = np.nan_to_num(g["hi"].to_numpy(float) - v)
        ax.bar(xs + (j - 0.5) * w, np.nan_to_num(v), w, color=col, label=grp, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], capsize=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(P.BAND_LABELS, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Pollution headlines per 1,000 supplement headlines")
    ax.set_title("Coverage by same-day AQI band: Delhi vs other city desks (exact Poisson 95% CI)")
    ax.legend()
    _save(fig, figd / "fig_q2_band_response.png")

    update_results("q2", res, out)
    print("Q2 done")
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
