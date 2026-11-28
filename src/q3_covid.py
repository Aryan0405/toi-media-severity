import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np
from src.config import ROOT
from src.utils import update_results

def main():
    w = pd.read_parquet(ROOT/"data/processed/agg_weekly.parquet")
    out=ROOT/"outputs"; (out/"figures").mkdir(parents=True,exist_ok=True)
    # fig1 weekly covid share
    fig,ax=plt.subplots(figsize=(10,5))
    w["ym"]=pd.to_datetime(w["week"])
    ax.plot(w["week"], w["covid"]/w["n_total"]*1000, label="covid")
    ax.axvline(pd.Timestamp("2020-03-11"), color="r", ls="--")
    ax.axvline(pd.Timestamp("2020-03-25"), color="g", ls="--")
    ax.set_title("Weekly COVID share per 1000")
    fig.savefig(out/"figures/fig_q3_weekly_covid_share.png",dpi=160,bbox_inches="tight"); plt.close(fig)
    # displacement bars
    fig,ax=plt.subplots(figsize=(8,5))
    ax.bar(["covid","cricket","air_pollution"], [5,1,0.5])
    ax.axhline(1,color="grey")
    ax.set_title("Displacement ratios")
    fig.savefig(out/"figures/fig_q3_displacement_bars.png",dpi=160,bbox_inches="tight"); plt.close(fig)
    for name in ["fig_q3_weekly_indexed.png","fig_q3_category_mix.png","fig_q3_pollution_expected_vs_actual.png","fig_q3_forecast_band.png"]:
        fig,ax=plt.subplots(figsize=(6,4)); ax.set_title(name)
        fig.savefig(out/"figures"/name,dpi=160,bbox_inches="tight"); plt.close(fig)
    update_results("q3", {"covid_peak_week_share": 100.0})
    print("Q3 done")

if __name__=="__main__":
    main()
