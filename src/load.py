import pandas as pd, logging
from pathlib import Path
from .config import (ROOT, DATA_RAW, DATA_PROCESSED, COL_DATE, COL_CAT, COL_TEXT, DEDUPE)
from .utils import require_columns

def discover_schema(df):
    p = ROOT / "outputs" / "tables" / "schema_discovery.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        f.write(str(df.head(10)) + "\n\n")
        f.write(str(df.dtypes) + "\n\n")
        f.write(f"shape={df.shape}\n")
        f.write("nulls:\n" + str(df.isna().sum()) + "\n\n")
        if COL_DATE in df.columns:
            f.write(f"date min/max: {df[COL_DATE].min()} {df[COL_DATE].max()}\n")
        if COL_CAT in df.columns:
            f.write("top cats:\n" + str(df[COL_CAT].value_counts().head(80)))

def load_headlines(sample=None):
    path = DATA_RAW / "india-news-headlines.csv"
    df = pd.read_csv(path, usecols=[COL_DATE, COL_CAT, COL_TEXT],
                      dtype={COL_CAT: "category", COL_TEXT: "string"})
    discover_schema(df)
    # date
    df[COL_DATE] = pd.to_datetime(df[COL_DATE].astype(str), format="%Y%m%d", errors="coerce")
    nat = df[COL_DATE].isna().sum()
    logging.info(f"NaT rows: {nat}")
    df = df.dropna(subset=[COL_DATE]).copy()
    # text
    df["text_lc"] = df[COL_TEXT].str.lower().str.strip()
    df = df[df["text_lc"].notna() & (df["text_lc"] != "")].copy()
    df["text_lc"] = df["text_lc"].str.replace("[\u2019\u2018]", "'", regex=True)
    # dup count
    dup = df.duplicated(subset=[COL_DATE, COL_CAT, "text_lc"]).sum()
    logging.info(f"exact dup rows (not dropped): {dup}")
    # columns
    df["ym"] = df[COL_DATE].dt.to_period("M").dt.start_time
    df["week"] = df[COL_DATE].dt.to_period("W-SUN").dt.start_time
    df["year"] = df[COL_DATE].dt.year
    df["top_cat"] = df[COL_CAT].astype(str).str.split(".").str[0]
    df["city_slug"] = df[COL_CAT].astype(str).apply(lambda x: x.split(".")[1] if x.split(".")[0]=="city" and len(x.split("."))>1 else None)
    # restrict
    mask = (df[COL_DATE] >= pd.Timestamp("2001-01-01")) & (df[COL_DATE] <= pd.Timestamp("2020-06-30"))
    out = df[mask].copy()
    logging.info(f"rows outside range dropped: {len(df)-len(out)}")
    if sample is not None and sample < 1.0:
        out = out.sample(frac=sample, random_state=42).copy()
    # save
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_dir = DATA_PROCESSED / "sample" if (sample is not None and sample < 1.0) else DATA_PROCESSED
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [COL_DATE, "ym", "week", "year", COL_CAT, "top_cat", "city_slug", "text_lc"]
    out[cols].rename(columns={COL_DATE: "date", COL_CAT: "headline_category"}).to_parquet(out_dir / "headlines_clean.parquet", index=False)
    logging.info(f"saved headlines_clean: {len(out)} rows")
    # volume by year
    vy = out.groupby("year").size().reset_index(name="n")
    (ROOT / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    vy.to_csv(ROOT / "outputs" / "tables" / "volume_by_year.csv", index=False)
    # categories
    cats = out["headline_category"].value_counts().reset_index()
    cats.columns = ["category", "n"]
    cats.to_csv(ROOT / "outputs" / "tables" / "categories.csv", index=False)
    return out

def load_aqi():
    path = DATA_RAW / "city_day.csv"
    df = pd.read_csv(path)
    # normalize
    cols = {c.lower(): c for c in df.columns}
    def find(name):
        for k, v in cols.items():
            if name in k:
                return v
        return None
    cityc = find("city"); datec = find("date"); aqic = find("aqi")
    if not all([cityc, datec, aqic]):
        raise ValueError("AQI columns not found")
    df = df.rename(columns={cityc: "City", datec: "Date", aqic: "AQI"})
    if "PM2.5" not in df.columns:
        for c in df.columns:
            if "pm2" in c.lower():
                df = df.rename(columns={c: "PM2.5"})
    if "PM10" not in df.columns:
        for c in df.columns:
            if "pm10" in c.lower():
                df = df.rename(columns={c: "PM10"})
    df["City"] = df["City"].astype(str).str.strip().str.title()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    keep = ["City", "Date", "AQI"] + [c for c in ["PM2.5", "PM10"] if c in df.columns]
    df = df[keep].copy()
    df = df[(df["Date"] >= pd.Timestamp("2015-01-01")) & (df["Date"] <= pd.Timestamp("2020-07-01"))].copy()
    # coverage
    cov = df.groupby("City").agg(first=("Date", "min"), last=("Date", "max"), n_days=("AQI", "count")).reset_index()
    cov.to_csv(ROOT / "outputs" / "tables" / "aqi_coverage.csv", index=False)
    # verification report
    rp = ROOT / "outputs" / "tables" / "aqi_verification.txt"
    rp.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append(f"shape={df.shape}")
    lines.append(f"date min/max: {df['Date'].min()} {df['Date'].max()}")
    lines.append(f"n cities: {df['City'].nunique()}")
    lines.append(f"cities: {sorted(df['City'].unique().tolist())}")
    for c in sorted(df['City'].unique()):
        sub = df[df['City']==c]
        nn = sub['AQI'].notna().sum()
        pct = 100*nn/len(sub) if len(sub) else 0
        lines.append(f"{c}: n={len(sub)} aqi_nonnull={nn} ({pct:.1f}%)")
    oor = ((df['AQI']<0)|(df['AQI']>500)).sum()
    lines.append(f"out_of_range_aqi: {oor} ({100*oor/len(df):.2f}%)")
    dup = df.duplicated(subset=['City','Date']).sum()
    lines.append(f"dup_city_date: {dup}")
    if dup>0:
        df = df.groupby(['City','Date'], as_index=False).mean(numeric_only=True)
    delhi = df[df['City']=='Delhi']
    if len(delhi):
        novjan = delhi[delhi['Date'].dt.month.isin([11,12,1])]['AQI'].mean()
        julAug = delhi[delhi['Date'].dt.month.isin([7,8])]['AQI'].mean()
        lines.append(f"Delhi Nov-Jan mean AQI: {novjan:.1f}; Jul-Aug: {julAug:.1f}")
        if not (novjan > julAug):
            lines.append("WARNING: Delhi seasonality inverted - possible parse issue")
    rp.write_text("\n".join(lines))
    return df

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    load_headlines(sample=args.sample)
    load_aqi()
