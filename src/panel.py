"""Shared helpers for the city-level analyses (Q2, Q3)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from .config import CITY_ALIASES, DATA_RAW, DATA_PROCESSED

# Extra spellings seen in print for places with unusual transliterations
EXTRA_TEXT_PATTERNS = {
    "Brajrajnagar": ["brajarajnagar", "braj raj nagar"],
    "Jorapokhar": ["jorapokhari", "jora pokhar"],
}
AQI_CAP = 500
SUSPECT_SHARE_OVER_CAP = 0.05

BAND_BINS = [-0.01, 50, 100, 200, 300, 400, np.inf]
BAND_LABELS = ["Good (0-50)", "Satisfactory (51-100)", "Moderate (101-200)",
               "Poor (201-300)", "Very Poor (301-400)", "Severe (401+)"]


def read_aqi(path=None):
    """Return daily AQI with columns aqi_city, date, AQI (2015-01-01..2020-07-01), one row per city-day."""
    path = Path(path) if path else DATA_RAW / "city_day.csv"
    df = pd.read_csv(path)
    low = {c.lower().strip(): c for c in df.columns}

    def pick(name):
        if name in low:
            return low[name]
        for k, v in low.items():
            if name in k and "bucket" not in k:
                return v
        raise ValueError(f"AQI file: no column like '{name}' in {list(df.columns)}")

    out = pd.DataFrame({
        "aqi_city": df[pick("city")].astype(str).str.strip().str.title(),
        "date": pd.to_datetime(df[pick("date")], errors="coerce"),
        "AQI": pd.to_numeric(df[pick("aqi")], errors="coerce"),
    })
    out = out.dropna(subset=["date"])
    out = out[(out["date"] >= "2015-01-01") & (out["date"] <= "2020-07-01")]
    out = out.groupby(["aqi_city", "date"], as_index=False)["AQI"].mean()
    # The CPCB index tops out at 500; larger values are extrapolations or sensor/computation artifacts.
    out["aqi_raw"] = out["AQI"]
    out["AQI"] = out["AQI"].clip(upper=AQI_CAP)
    return out


def aqi_quality(aqi, thr=SUSPECT_SHARE_OVER_CAP):
    """Per-city AQI sanity table. A city is 'suspect' if more than `thr` of its valid days exceed the 500 cap."""
    v = aqi.dropna(subset=["aqi_raw"])
    g = v.groupby("aqi_city").agg(
        n_valid=("aqi_raw", "size"),
        share_over500=("aqi_raw", lambda x: float((x > AQI_CAP).mean())),
        mean_raw=("aqi_raw", "mean"), max_raw=("aqi_raw", "max"), mean_capped=("AQI", "mean")).reset_index()
    g["suspect"] = g["share_over500"] > thr
    return g


def resolve_supplements(actual_slugs):
    """Map AQI cities to TOI city supplements (city.<slug>). One slug belongs to at most one AQI city.

    Cities whose own name is an actual slug are served first, so 'Kochi' claims city.kochi
    before 'Ernakulam' can.
    """
    actual = set(actual_slugs)
    cand = {c: [s for s in info["category_slugs"] if s in actual] for c, info in CITY_ALIASES.items()}
    order = sorted(CITY_ALIASES, key=lambda c: (c.lower() not in cand[c], c))
    slug_to_city, city_to_slugs, notes = {}, {}, {}
    for c in order:
        free = [s for s in cand[c] if s not in slug_to_city]
        if free:
            city_to_slugs[c] = free
            for s in free:
                slug_to_city[s] = c
        elif cand[c]:
            notes[c] = "supplement slug already assigned to " + ",".join(sorted({slug_to_city[s] for s in cand[c]}))
    rows = []
    for c in sorted(CITY_ALIASES):
        rows.append({"aqi_city": c, "candidate_slugs": ",".join(CITY_ALIASES[c]["category_slugs"]),
                     "resolved_slugs": ",".join(city_to_slugs.get(c, [])),
                     "has_city_supplement": c in city_to_slugs, "note": notes.get(c, "")})
    return city_to_slugs, slug_to_city, pd.DataFrame(rows)


def city_regex(city):
    pats = list(CITY_ALIASES[city]["text_patterns"]) + EXTRA_TEXT_PATTERNS.get(city, [])
    return r"\b(?:" + "|".join(re.escape(p) for p in pats) + r")\b"


def build_model_frame(proc_dir=None, aqi_path=None, drop_suspect=True):
    """Daily frame for supplement cities: headline counts joined with AQI (3-day mean and lags 0-7)."""
    proc = Path(proc_dir) if proc_dir else DATA_PROCESSED
    dc = pd.read_parquet(proc / "agg_daily_city.parquet")
    dc["date"] = pd.to_datetime(dc["date"])
    aqi = read_aqi(aqi_path)
    if drop_suspect:
        bad = set(aqi_quality(aqi).query("suspect")["aqi_city"])
        aqi = aqi[~aqi["aqi_city"].isin(bad)]
    frames = []
    for city, g in aqi.groupby("aqi_city"):
        s = g.set_index("date")["AQI"].sort_index().asfreq("D")
        f = pd.DataFrame({"AQI": s})
        f["aqi_100"] = s.rolling(3, min_periods=2).mean() / 100.0
        for L in range(8):
            f[f"lag{L}"] = s.shift(L) / 100.0
        f["aqi_city"] = city
        frames.append(f.rename_axis("date").reset_index())
    aq = pd.concat(frames, ignore_index=True)
    mf = dc.merge(aq, on=["aqi_city", "date"], how="inner")
    mf["city"] = mf["aqi_city"]
    mf["year"] = mf["date"].dt.year.astype(str)
    mf["ym"] = mf["date"].dt.strftime("%Y-%m")
    mf["moy"] = mf["date"].dt.strftime("%m")
    mf["dow"] = mf["date"].dt.dayofweek.astype(str)
    return mf.sort_values(["aqi_city", "date"]).reset_index(drop=True)


def design_matrix(df, num_cols, fe):
    """Constant + numeric columns + dummies for each fixed-effect column (most frequent level is the reference)."""
    X = pd.DataFrame({"const": 1.0}, index=df.index)
    for c in num_cols:
        X[c] = df[c].astype(float)
    for f in fe:
        lev = df[f].astype(str)
        d = pd.get_dummies(lev, prefix=f, dtype=float)
        ref = f"{f}_{lev.value_counts().idxmax()}"
        d = d.drop(columns=[ref])
        X = pd.concat([X, d], axis=1)
    return X
