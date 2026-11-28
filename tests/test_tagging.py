import pandas as pd
from src.tagging import tag_topics

def make_df(texts, dates=None, cats=None):
    n = len(texts)
    if dates is None:
        dates = ["2020-04-01"]*n
    if cats is None:
        cats = ["india"]*n
    df = pd.DataFrame({"text_lc": texts, "date": pd.to_datetime(dates), "headline_category": cats})
    df["headline_category"] = df["headline_category"].astype("category")
    return tag_topics(df)

def test_air_positive():
    df = make_df(["Delhi air quality turns severe, AQI hits 450"])
    assert df["air_pollution"].iloc[0] == True

def test_air_negative_noise():
    df = make_df(["Noise pollution levels rise during festival"])
    assert df["air_pollution"].iloc[0] == False

def test_farmer_positive():
    df = make_df(["Farmer suicides rise in Vidarbha"])
    assert df["farmer_distress"].iloc[0] == True

def test_farmer_negative():
    df = make_df(["Farmers sell mangoes at fair"])
    assert df["farmer_distress"].iloc[0] == False

def test_covid_date_gated():
    df = make_df(["Kashmir lockdown enters day 5"], dates=["2019-08-15"])
    assert df["covid"].iloc[0] == False
    df2 = make_df(["Kashmir lockdown enters day 5"], dates=["2020-04-15"])
    assert df2["covid"].iloc[0] == True

def test_covid_corona_beer():
    df = make_df(["Corona beer sales rise"])
    assert df["covid"].iloc[0] == False

def test_water_negative():
    df = make_df(["Oil tanker hits truck"])
    assert df["water_crisis"].iloc[0] == False

def test_water_positive():
    df = make_df(["Chennai water crisis deepens as reservoirs dry"])
    assert df["water_crisis"].iloc[0] == True
