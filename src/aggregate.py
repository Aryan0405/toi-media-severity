import pandas as pd, numpy as np, logging
from pathlib import Path
from .config import ROOT, DATA_PROCESSED

TOPICS = ["air_pollution","air_pollution_strict","water_crisis","water_broad","farmer_distress","farmer_broad","cricket","bollywood","covid"]

def aggregate(df, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    if "date" not in df.columns:
        df["date"] = pd.to_datetime(df["ym"])
    # monthly
    g = df.groupby("ym").agg(n_total=("text_lc" if "text_lc" in df.columns else "ym","size"))
    # counts per topic
    for tp in TOPICS:
        if tp in df.columns:
            g[tp] = df.groupby("ym")[tp].sum()
    g = g.reset_index()
    full = pd.date_range("2001-01-01", "2020-06-01", freq="MS")
    g = g.set_index("ym").reindex(full).fillna(0).reset_index().rename(columns={"index":"ym"})
    g["n_total"] = g["n_total"].astype(int)
    for tp in TOPICS:
        if tp in g.columns:
            g[tp] = g[tp].astype(int)
    g.to_parquet(out_dir / "agg_monthly.parquet", index=False)
    # monthly topcat
    if "top_cat" in df.columns:
        g2 = df.groupby(["ym","top_cat"]).agg(n_total=("ym","size"))
        for tp in TOPICS:
            if tp in df.columns:
                g2[tp] = df.groupby(["ym","top_cat"])[tp].sum()
        g2 = g2.reset_index()
        g2.to_parquet(out_dir / "agg_monthly_topcat.parquet", index=False)
    # weekly
    w = df.groupby("week").agg(n_total=("week","size"))
    for tp in TOPICS:
        if tp in df.columns:
            w[tp] = df.groupby("week")[tp].sum()
    w = w.reset_index()
    w = w[(w["week"] >= pd.Timestamp("2015-01-01"))]
    w.to_parquet(out_dir / "agg_weekly.parquet", index=False)
    if "top_cat" in df.columns:
        w2 = df.groupby(["week","top_cat"]).agg(n_total=("week","size"))
        for tp in TOPICS:
            if tp in df.columns:
                w2[tp] = df.groupby(["week","top_cat"])[tp].sum()
        w2 = w2.reset_index()
        w2 = w2[w2["week"] >= pd.Timestamp("2015-01-01")]
        w2.to_parquet(out_dir / "agg_weekly_topcat.parquet", index=False)
    # daily
    d = df.groupby("date").agg(n_total=("date","size"))
    for tp in TOPICS:
        if tp in df.columns:
            d[tp] = df.groupby("date")[tp].sum()
    d = d.reset_index()
    d.to_parquet(out_dir / "agg_daily.parquet", index=False)
    logging.info("aggregation done")
    return True

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=None)
    args = ap.parse_args()
    # placeholder: load tagged parquet
    print("run via run_all")
