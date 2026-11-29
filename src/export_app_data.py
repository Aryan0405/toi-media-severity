"""Write the small files the Streamlit app needs into app_data/ (safe to commit; the raw data is not)."""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ROOT, DATA_PROCESSED, APP_DATA

PARQUETS = ["agg_monthly.parquet", "agg_monthly_topcat.parquet", "agg_weekly.parquet",
            "agg_weekly_topcat.parquet", "agg_daily.parquet"]
TOPIC_COLS = ["air_pollution", "water_crisis", "farmer_distress", "cricket", "bollywood", "covid"]
MAX_FILE_MB, MAX_TOTAL_MB = 25, 100


def run(proc_dir=None, out_dir=None, app_dir=None, per_topic_year=100):
    proc = Path(proc_dir) if proc_dir else DATA_PROCESSED
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    app = Path(app_dir) if app_dir else APP_DATA
    app.mkdir(parents=True, exist_ok=True)
    for f in PARQUETS:
        if (proc / f).exists():
            pd.read_parquet(proc / f).to_parquet(app / f, index=False)
    tables = list((out / "tables").glob("q[123]_*.csv")) + [out / "tables" / n for n in ("city_mapping.csv", "volume_by_year.csv")]
    for t in tables:
        if t.exists():
            shutil.copy(t, app / t.name)
    if (out / "results.json").exists():
        shutil.copy(out / "results.json", app / "results.json")

    # small random sample of tagged headlines (lower-cased text) for the browser tab
    tag_file = proc / "headlines_tagged.parquet"
    if tag_file.exists():
        cols = ["date", "headline_category", "text_lc"] + TOPIC_COLS
        tg = pd.read_parquet(tag_file, columns=cols)
        tg["date"] = pd.to_datetime(tg["date"])
        tg["year"] = tg["date"].dt.year
        parts = []
        for t in TOPIC_COLS:
            sub = tg[tg[t].astype(bool)]
            if len(sub):
                rng = np.random.default_rng(42)
                samp = sub.assign(_r=rng.random(len(sub))).sort_values("_r").groupby("year").head(per_topic_year)
                parts.append(pd.DataFrame({"date": samp["date"], "year": samp["year"], "category": samp["headline_category"].astype(str),
                                           "topic": t, "headline": samp["text_lc"].astype(str)}))
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet(app / "headline_sample.parquet", index=False)
    total = 0.0
    for f in app.glob("*"):
        mb = f.stat().st_size / 1e6
        total += mb
        if mb > MAX_FILE_MB:
            raise RuntimeError(f"{f.name} is {mb:.1f} MB (> {MAX_FILE_MB} MB); too large to commit")
    if total > MAX_TOTAL_MB:
        raise RuntimeError(f"app_data is {total:.1f} MB (> {MAX_TOTAL_MB} MB)")
    print(f"export_app_data: {len(list(app.glob('*')))} files, {total:.1f} MB in {app}")
    return True


if __name__ == "__main__":
    run()
