"""Streamlit explorer: Does Indian media attention follow real-world severity?

Reads only the small files in app_data/ (created by `python run_all.py` or `python -m src.export_app_data`).
Run:  streamlit run app.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app_data"
FIG = ROOT / "outputs" / "figures"
TOPICS = ["air_pollution", "water_crisis", "farmer_distress", "cricket", "bollywood", "covid"]
SRC = "Source: Times of India headlines (Harvard Dataverse, doi 10.7910/DVN/DPQMQH); CPCB AQI via Kaggle"

st.set_page_config(page_title="TOI attention vs severity", layout="wide")


@st.cache_data
def read_parquet(name):
    return pd.read_parquet(APP / name)


@st.cache_data
def read_csv(name):
    return pd.read_csv(APP / name)


@st.cache_data
def read_results():
    return json.loads((APP / "results.json").read_text())


def show_fig(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)


def tab_findings(R):
    q1, q2, q3 = R.get("q1", {}), R.get("q2", {}), R.get("q3", {})
    win = q1.get("regimes", {}).get("stable_window", ["?", "?"])
    st.subheader("Key numbers")
    c = st.columns(4)
    t = q1.get("trend_stable_window", {}).get("air_pollution", {})
    if "irr_per_year" in t:
        c[0].metric(f"Air pollution share, per year ({win[0]}-{win[1]})", f"{(t['irr_per_year'] - 1) * 100:+.0f}%",
                    f"95% CI {(t['irr_lo95'] - 1) * 100:.0f}% to {(t['irr_hi95'] - 1) * 100:.0f}%", delta_color="off")
    a = q2.get("cross_city", {}).get("A_all", {})
    if "spearman_rho" in a:
        c[1].metric("Coverage vs AQI across cities (Spearman rho)", f"{a['spearman_rho']:.2f}", f"n = {a['n']} cities", delta_color="off")
    e = q2.get("delhi_excess_A", {})
    if e.get("ratio_actual_over_predicted") is not None:
        lo, hi = (e.get("ratio_ci95_bootstrap") or [None, None])
        c[2].metric("Delhi coverage vs prediction", f"{e['ratio_actual_over_predicted']:.1f}x",
                    f"95% CI {lo:.1f} to {hi:.1f}" if lo is not None else "", delta_color="off")
    cv = q3.get("covid", {}).get("share_per1000_mean_mar_jun")
    if cv is not None:
        c[3].metric("COVID share of headlines, Mar-Jun 2020", f"{cv / 10:.0f}%")
    st.info("The headline archive is a fixed-size daily sample (about 700/day from 2011, 500/day from 2019; far fewer and erratic before). "
            "Trend analysis therefore uses only the stable window, and all shares are relative.")
    col1, col2 = st.columns(2)
    with col1:
        show_fig("fig_q1_issues_vs_entertainment.png")
        show_fig("fig_q2_band_response.png")
    with col2:
        show_fig("fig_q2_scatter_city.png")
        show_fig("fig_q3_displacement_bars.png")


def tab_trends():
    m = read_parquet("agg_monthly.parquet").copy()
    m["ym"] = pd.to_datetime(m["ym"])
    m = m[m["n_total"] > 0]
    reg = read_csv("q1_regimes.csv")
    stable_years = reg.loc[reg["regime"] == "stable cap", "year"]
    first_stable = int(stable_years.min()) if len(stable_years) else 2011
    c1, c2, c3, c4 = st.columns(4)
    topics = c1.multiselect("Topics", TOPICS, default=["air_pollution", "water_crisis", "farmer_distress", "cricket", "bollywood"])
    window = c2.radio("Period", [f"Stable window ({first_stable}-2019)", f"{first_stable} to mid-2020", "All years (early years unreliable)"])
    smooth = c3.slider("Smoothing (months)", 1, 24, 12)
    mode = c4.radio("Y axis", ["Per 1,000 headlines", "Raw count"])
    if window.startswith("Stable"):
        m = m[(m["ym"].dt.year >= first_stable) & (m["ym"].dt.year <= 2019)]
    elif window.startswith(str(first_stable)):
        m = m[m["ym"].dt.year >= first_stable]
    fig, ax = plt.subplots(figsize=(11, 5))
    for t in topics:
        y = 1000 * m[t] / m["n_total"] if mode.startswith("Per") else m[t]
        ax.plot(m["ym"], y.rolling(smooth, min_periods=max(1, smooth // 2)).mean(), label=t)
    if window.startswith("All"):
        ax.axvspan(m["ym"].min(), pd.Timestamp(f"{first_stable}-01-01"), color="grey", alpha=0.18)
        ax.text(0.01, 0.95, "grey = archive not comparable", transform=ax.transAxes, fontsize=8, va="top")
    ax.set_ylabel("Headlines per 1,000" if mode.startswith("Per") else "Headlines per month")
    ax.legend(fontsize=8)
    ax.set_title("Topic coverage over time")
    fig.text(0.01, -0.02, SRC, fontsize=7, color="gray")
    st.pyplot(fig)
    plt.close(fig)
    tt = read_csv("q1_trend_stable.csv").rename(columns={"Unnamed: 0": "topic"})
    st.markdown("**Trend in the stable window** (Poisson, change in share per year)")
    show = tt[["topic", "irr_per_year", "irr_lo95", "irr_hi95", "implied_change_over_window"]].copy()
    show.columns = ["topic", "rate per year (x)", "CI low", "CI high", "implied change over window (x)"]
    st.dataframe(show.round(3), use_container_width=True, hide_index=True)
    with st.expander("Volume regimes of the archive"):
        show_fig("fig_q1_volume_regimes.png")
        st.dataframe(reg.round(2), use_container_width=True, hide_index=True)


def tab_cities():
    ct = read_csv("q2_neglected_cities.csv")
    measure = st.radio("Attention measure", ["A: city-desk share (per 1,000 desk headlines)", "B: share of headlines naming the city (per 1,000)"], horizontal=True)
    ycol = "shareA_per1000" if measure.startswith("A") else "rateB_per1000"
    d = ct.dropna(subset=[ycol, "mean_aqi"])
    fig, ax = plt.subplots(figsize=(10, 6))
    ok = d[~d["suspect_aqi"].astype(bool)]
    bad = d[d["suspect_aqi"].astype(bool)]
    ax.scatter(ok["mean_aqi"], ok[ycol], s=45, color="tab:blue")
    if len(bad):
        ax.scatter(bad["mean_aqi"], bad[ycol], s=45, color="lightgray", marker="x", label="excluded (implausible AQI)")
    dl = d[d["aqi_city"] == "Delhi"]
    ax.scatter(dl["mean_aqi"], dl[ycol], s=100, color="crimson", zorder=5, label="Delhi")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.annotate(r["aqi_city"], (r["mean_aqi"], r[ycol]), xytext=(4, 4 if i % 2 else -9), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Mean AQI (capped at 500), 2015-2020")
    ax.set_ylabel("Pollution headlines per 1,000")
    ax.legend(fontsize=8)
    fig.text(0.01, -0.02, SRC, fontsize=7, color="gray")
    st.pyplot(fig)
    plt.close(fig)
    st.markdown("**Per-city detail** (observed / expected = actual coverage divided by what the non-Delhi pattern predicts at that AQI)")
    cols = [c for c in ["aqi_city", "n_city_years", "mean_aqi", "shareA_per1000", "rateB_per1000", "ratioA", "ratioB", "B_men", "flag"] if c in ct.columns]
    st.dataframe(ct[cols].round(2), use_container_width=True, hide_index=True)
    city = st.selectbox("City-year detail", sorted(ct["aqi_city"]))
    try:
        cy = read_csv("q2_city_year_panel.csv")
        st.dataframe(cy[cy["aqi_city"] == city][["year", "n_days", "mean_aqi", "poor_share", "A_pol", "A_tot", "B_pol", "B_men"]].round(2), hide_index=True)
    except Exception:
        pass
    show_fig("fig_q2_band_response.png")
    show_fig("fig_q2_city_irr_forest.png")


def tab_covid():
    w = read_parquet("agg_weekly.parquet").copy()
    w["week"] = pd.to_datetime(w["week"])
    w = w[(w["week"] >= "2019-10-01") & (w["week"] <= "2020-06-22")]
    topics = st.multiselect("Topics", TOPICS, default=["covid", "air_pollution", "cricket", "bollywood"], key="covid_topics")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for t in topics:
        ax.plot(w["week"], 1000 * w[t] / w["n_total"], label=t)
    for d, lab in [("2020-03-11", "WHO pandemic"), ("2020-03-25", "India lockdown")]:
        ax.axvline(pd.Timestamp(d), color="k", ls="--", lw=0.8)
    ax.set_ylabel("Headlines per 1,000")
    ax.legend(fontsize=8)
    fig.text(0.01, -0.02, SRC, fontsize=7, color="gray")
    st.pyplot(fig)
    plt.close(fig)
    disp = read_csv("q3_displacement.csv")
    base = st.radio("Baseline window", sorted(disp["baseline"].unique(), reverse=True), horizontal=True)
    cols = [c for c in ["topic", "per_day_post", "per_day_base", "ratio_per_day", "ratio_lo95", "ratio_hi95", "verdict", "share_ratio", "share_verdict"] if c in disp.columns]
    st.dataframe(disp[disp["baseline"] == base][cols].round(3), use_container_width=True, hide_index=True)
    st.caption("Total headlines per day are fixed by the archive (about 500 in both 2019 and 2020), so use the 2019 baseline for per-day ratios; "
               "against 2017-2019 read the share ratios.")
    show_fig("fig_q3_pollution_expected_vs_actual.png")


def tab_headlines():
    hs = read_parquet("headline_sample.parquet")
    c1, c2, c3 = st.columns(3)
    topic = c1.selectbox("Topic", sorted(hs["topic"].unique()))
    y0, y1 = int(hs["year"].min()), int(hs["year"].max())
    yrs = c2.slider("Years", y0, y1, (max(y0, 2011), y1))
    kw = c3.text_input("Keyword filter (optional)")
    if "seed" not in st.session_state:
        st.session_state.seed = 0
    if st.button("Resample"):
        st.session_state.seed += 1
    d = hs[(hs["topic"] == topic) & hs["year"].between(*yrs)]
    if kw:
        d = d[d["headline"].str.contains(re.escape(kw.lower()), na=False)]
    st.caption(f"{len(d)} sampled headlines match (up to 100 per topic per year were kept; text is lower-cased)")
    if len(d):
        st.dataframe(d.sample(min(50, len(d)), random_state=st.session_state.seed)[["date", "category", "headline"]], use_container_width=True, hide_index=True)


def tab_about():
    p = ROOT / "README.md"
    if p.exists():
        text = p.read_text(encoding="utf-8")
        for title in ["Read this first: the archive is not a consistent sample", "Method", "Limitations", "Data and licence"]:
            m = re.search(rf"## {re.escape(title)}\n(.*?)(?=\n## |\Z)", text, re.S)
            if m:
                st.subheader(title)
                st.markdown(m.group(1).replace("outputs/figures/", "").replace("![volume](fig_q1_volume_regimes.png)", ""))
    else:
        st.write("README.md not found.")


if not (APP / "results.json").exists():
    st.error("app_data/ is missing. Run `python run_all.py` (or `python -m src.export_app_data`) first.")
    st.stop()

R = read_results()
st.title("Does Indian media attention follow real-world severity?")
st.caption("Times of India headlines 2001 to mid-2020 + CPCB city-day AQI")
tabs = st.tabs(["Findings", "Trends", "Cities", "COVID", "Headlines", "About the data"])
for tab, fn in zip(tabs, [lambda: tab_findings(R), tab_trends, tab_cities, tab_covid, tab_headlines, tab_about]):
    with tab:
        try:
            fn()
        except Exception as ex:   # keep one broken tab from taking down the app
            st.error(f"This tab failed: {ex}")
