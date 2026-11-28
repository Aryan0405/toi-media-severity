import pandas as pd, numpy as np, tempfile, os
from pathlib import Path
from src.tagging import tag_topics

def test_smoke(tmp_path):
    dates = pd.date_range("2015-01-01","2020-06-30",freq="D")
    rows=[]
    for d in dates[:2000]:
        rows.append({"text_lc":"delhi air quality severe", "date":d, "headline_category":"city.delhi", "ym":d.to_period("M").start_time, "top_cat":"city", "city_slug":"delhi"})
    df=pd.DataFrame(rows)
    df["headline_category"]=df["headline_category"].astype("category")
    df=tag_topics(df)
    assert df["air_pollution"].sum()>0
    assert not df["air_pollution"].isna().any()
