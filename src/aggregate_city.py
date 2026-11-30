"""City-level aggregates built from headlines_tagged.parquet.

Outputs (in proc_dir):
  agg_daily_city.parquet          date x aqi_city (cities with a TOI city supplement): n_total, air_pollution, air_pollution_strict
  agg_monthly_city.parquet        same, monthly
  agg_city_mentions_daily.parquet date x aqi_city: headlines mentioning the city name, and how many of them are air-pollution headlines
  city_supplement_map.csv         AQI city -> TOI supplement slug(s)
"""
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_PROCESSED, CITY_ALIASES
from . import panel as P

log = logging.getLogger(__name__)


def run(proc_dir=None):
    proc = Path(proc_dir) if proc_dir else DATA_PROCESSED
    variants = ["air_pollution", "air_pollution_strict", "pollution_broad"]
    try:
        df = pd.read_parquet(proc / "headlines_tagged.parquet", columns=["date", "city_slug", "text_lc"] + variants)
    except Exception:                       # older tagged file without pollution_broad
        variants = ["air_pollution", "air_pollution_strict"]
        df = pd.read_parquet(proc / "headlines_tagged.parquet", columns=["date", "city_slug", "text_lc"] + variants)
    df["date"] = pd.to_datetime(df["date"])
    for v in variants:
        df[v] = df[v].astype(bool)

    # ---- supplement-based counts (Measure A) ----
    actual = sorted(df["city_slug"].dropna().astype(str).unique())
    city_to_slugs, slug_to_city, table = P.resolve_supplements(actual)
    table.to_csv(proc / "city_supplement_map.csv", index=False)
    print(table.to_string(index=False))
    if "Delhi" not in city_to_slugs:
        raise RuntimeError("Delhi does not resolve to a TOI city supplement; check outputs/tables/categories.csv "
                           "and CITY_ALIASES in src/config.py")
    sup = df[df["city_slug"].isin(list(slug_to_city))].copy()
    sup["aqi_city"] = sup["city_slug"].map(slug_to_city)
    agg_spec = {v: (v, "sum") for v in variants}
    daily = sup.groupby(["date", "aqi_city"]).agg(n_total=("aqi_city", "size"), **agg_spec).reset_index()
    daily.to_parquet(proc / "agg_daily_city.parquet", index=False)
    sup["ym"] = sup["date"].dt.to_period("M").dt.start_time
    monthly = sup.groupby(["ym", "aqi_city"]).agg(n_total=("aqi_city", "size"), **agg_spec).reset_index()
    monthly.to_parquet(proc / "agg_monthly_city.parquet", index=False)

    # ---- mention-based counts (Measure B) ----
    texts = df["text_lc"]
    pol = df["air_pollution"].to_numpy(dtype=bool)
    parts = []
    for city in CITY_ALIASES:
        mask = texts.str.contains(P.city_regex(city), regex=True, na=False).to_numpy(dtype=bool)
        if not mask.any():
            continue
        sub = pd.DataFrame({"date": df["date"].to_numpy()[mask], "pol": pol[mask]})
        g = sub.groupby("date").agg(n_mentions=("pol", "size"), n_pollution_mentions=("pol", "sum")).reset_index()
        g["aqi_city"] = city
        parts.append(g)
        log.info("mentions %s: %d", city, int(mask.sum()))
    ment = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["date", "n_mentions", "n_pollution_mentions", "aqi_city"])
    ment.to_parquet(proc / "agg_city_mentions_daily.parquet", index=False)
    print(f"aggregate_city done: {len(daily)} supplement city-days, {len(ment)} mention city-days")
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
