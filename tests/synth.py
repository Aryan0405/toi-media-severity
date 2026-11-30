"""Synthetic TOI-like headlines + AQI with a known effect, for end-to-end tests (no real data needed)."""
from pathlib import Path
import numpy as np
import pandas as pd

# city: (slug or None, mean AQI level, pollution-coverage base rate, AQI exponent)
CITIES = {
    "Delhi": ("delhi", 220, 0.040, 1.0),
    "Ahmedabad": ("ahmedabad", 700, 0.012, 1.0),   # implausible AQI (mostly >500): must be excluded
    "Mumbai": ("mumbai", 110, 0.012, 1.0),
    "Patna": ("patna", 190, 0.012, 1.0),
    "Lucknow": ("lucknow", 200, 0.012, 1.0),
    "Kolkata": ("kolkata", 130, 0.012, 1.0),
    "Kochi": ("kochi", 70, 0.012, 1.0),
    "Gurugram": ("gurgaon", 190, 0.012, 1.0),
    "Chennai": ("chennai", 80, 0.012, 1.0),
    "Ernakulam": (None, 60, 0.0, 1.0),
    "Talcher": (None, 200, 0.0, 1.0),
    "Aizawl": (None, 40, 0.0, 1.0),
}


def make_project(root, seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2015-01-01", "2020-07-01", freq="D")
    doy = dates.dayofyear.to_numpy()
    season = 1 + 0.6 * np.cos(2 * np.pi * (doy - 340) / 365)
    lock = np.asarray(dates >= "2020-03-25")
    covid_era = np.asarray(dates >= "2020-03-01")

    aqi_rows, aqi_true = [], {}
    for city, (slug, lvl, base, k) in CITIES.items():
        a = lvl * season * np.exp(rng.normal(0, 0.2, len(dates))) * np.where(lock, 0.6, 1.0)
        aqi_true[city] = a
        start = pd.Timestamp("2018-01-01") if city == "Talcher" else pd.Timestamp("2015-01-01")
        obs = a.copy()
        obs[rng.random(len(dates)) < 0.08] = np.nan
        df = pd.DataFrame({"City": city, "Date": dates.strftime("%Y-%m-%d"), "AQI": obs})
        aqi_rows.append(df[dates >= start])
    pd.concat(aqi_rows).to_csv(root / "data" / "raw" / "city_day.csv", index=False)

    recs = []
    mask_h = np.asarray(dates <= pd.Timestamp("2020-06-30"))
    for city, (slug, lvl, base, k) in CITIES.items():
        if slug is None:
            continue
        p = np.clip(base * (aqi_true[city] / 100) ** k * np.where(dates >= "2020-03-11", 0.5, 1.0), 0, 0.6)
        n = rng.poisson(10, len(dates))
        n[~mask_h] = 0
        day_idx = np.repeat(np.arange(len(dates)), n)
        pol = rng.random(len(day_idx)) < p[day_idx]
        ment = rng.random(len(day_idx)) < 0.3
        text = np.where(pol, f"{city.lower()} air quality turns severe aqi", np.where(ment, f"{city.lower()} civic body news", "local civic news"))
        recs.append(pd.DataFrame({"date": dates[day_idx], "headline_category": f"city.{slug}", "top_cat": "city",
                                  "city_slug": slug, "text_lc": text, "air_pollution": pol,
                                  "covid": False, "cricket": False, "bollywood": False}))
    # national headlines that mention cities
    names = list(CITIES)
    w = np.array([3 if c == "Delhi" else 1 for c in names], float)
    w /= w.sum()
    n = rng.poisson(40, len(dates))
    n[~mask_h] = 0
    di = np.repeat(np.arange(len(dates)), n)
    which = rng.choice(len(names), size=len(di), p=w)
    mention = rng.random(len(di)) < 0.4
    lvls = np.array([CITIES[c][1] for c in names])
    pol_p = np.clip(0.01 * (np.array([aqi_true[c][i] for c, i in zip(np.array(names)[which], di)]) / 100), 0, 0.5)
    pol = mention & (rng.random(len(di)) < pol_p)
    cov = covid_era[di] & (rng.random(len(di)) < 0.35)
    cname = np.array(names)[which]
    text = np.where(cov, "coronavirus cases rise", np.where(pol, [f"{c.lower()} smog pollution worsens" for c in cname],
                    np.where(mention, [f"minister visits {c.lower()}" for c in cname], "parliament session continues")))
    recs.append(pd.DataFrame({"date": dates[di], "headline_category": "india", "top_cat": "india", "city_slug": None,
                              "text_lc": text, "air_pollution": pol & ~cov, "covid": cov, "cricket": False, "bollywood": False}))
    # sport / entertainment
    for cat, top, col, rate in [("sports.cricket", "sports", "cricket", 6), ("entertainment.hindi.bollywood", "entertainment", "bollywood", 9)]:
        n = rng.poisson(rate, len(dates)) * np.where(lock & (col == "cricket"), 0.1, 1.0)
        n = rng.poisson(n)
        n[~mask_h] = 0
        di = np.repeat(np.arange(len(dates)), n)
        recs.append(pd.DataFrame({"date": dates[di], "headline_category": cat, "top_cat": top, "city_slug": None,
                                  "text_lc": f"{col} news", "air_pollution": False, "covid": False,
                                  "cricket": col == "cricket", "bollywood": col == "bollywood"}))
    df = pd.concat(recs, ignore_index=True)
    df["air_pollution_strict"] = df["air_pollution"]
    df["pollution_broad"] = df["air_pollution"]
    for c in ["water_crisis", "water_broad", "farmer_distress", "farmer_broad"]:
        df[c] = rng.random(len(df)) < 0.003
    df["ym"] = df["date"].dt.to_period("M").dt.start_time
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    df["year"] = df["date"].dt.year
    df["headline_category"] = df["headline_category"].astype("category")
    df.to_parquet(root / "data" / "processed" / "headlines_tagged.parquet", index=False)
    return df
