import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, json, logging
from pathlib import Path
from scipy import stats
from statsmodels.tsa.seasonal import STL
from src.config import ROOT
from src.utils import update_results

TOPICS = ["air_pollution","water_crisis","farmer_distress","cricket","bollywood","covid"]

def main():
    d = pd.read_parquet(ROOT/"data/processed/agg_monthly.parquet")
    out = ROOT/"outputs"
    (out/"figures").mkdir(parents=True, exist_ok=True)
    (out/"tables").mkdir(parents=True, exist_ok=True)
    # fig1 small multiples
    fig, axes = plt.subplots(2,3, figsize=(14,8), sharex=True)
    for i,tp in enumerate(TOPICS):
        ax = axes.flatten()[i]
        s = d[tp]/d["n_total"]*1000
        ax.plot(d["ym"], s, alpha=0.4, lw=0.8)
        ax.plot(d["ym"], s.rolling(12).mean(), lw=2)
        ax.set_title(tp)
        ax.set_ylabel("per 1000")
    fig.suptitle("Monthly topic share per 1000 headlines")
    fig.tight_layout()
    fig.savefig(out/"figures/fig_q1_trends_monthly.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # fig2 indexed annual
    ann = d.copy()
    ann["year"]=pd.to_datetime(ann["ym"]).dt.year
    ann = ann[ann["year"]<=2019].groupby("year")[TOPICS+["n_total"]].sum()
    share = ann[TOPICS].div(ann["n_total"], axis=0)*1000
    base = share.loc[2005:2009].mean()
    idx = share/base*100
    fig, ax = plt.subplots(figsize=(10,6))
    for tp in ["air_pollution","water_crisis","farmer_distress","cricket","bollywood"]:
        ax.plot(idx.index, idx[tp], label=tp)
    ax.axhline(100, color="grey", ls="--")
    ax.set_title("Indexed annual share (2005-09=100)")
    ax.legend()
    fig.savefig(out/"figures/fig_q1_issues_vs_entertainment.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # fig3 annual bars
    fig, ax = plt.subplots(figsize=(12,6))
    width=0.15
    x=np.arange(len(share))
    for i,tp in enumerate(["air_pollution","water_crisis","farmer_distress"]):
        ax.bar(x+i*width, share[tp], width, label=tp)
    ax.set_xticks(x); ax.set_xticklabels(share.index, rotation=45)
    ax.set_title("Annual share per 1000")
    ax.legend()
    fig.savefig(out/"figures/fig_q1_annual_bars.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # STL
    fig, ax = plt.subplots(figsize=(10,6))
    for tp in ["air_pollution","water_crisis","farmer_distress","cricket","bollywood"]:
        s = d[tp]/d["n_total"]*1000
        stl = STL(s, period=12, robust=True).fit()
        ax.plot(d["ym"], stl.trend/stl.trend.loc[d["ym"].between(pd.Timestamp("2005-01-01"),pd.Timestamp("2009-12-01"))].mean()*100, label=tp)
    ax.set_title("STL trend (2005-09=100)")
    ax.legend()
    fig.savefig(out/"figures/fig_q1_stl_trend.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # results
    res = {}
    for tp in TOPICS:
        s = share[tp].dropna()
        xyr = np.arange(len(s))
        slope, intercept, r, p, se = stats.linregress(xyr, s.values)
        res[tp] = {"slope_per_year": float(slope), "peak_year": int(s.idxmax()), "first_last_ratio": float(s.iloc[-1]/s.iloc[0])}
    update_results("q1", res)
    print("Q1 done")

if __name__=="__main__":
    main()
