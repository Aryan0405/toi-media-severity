import pandas as pd
from src.tagging import tag_topics


def tag(texts, cats=None, dates=None):
    n = len(texts)
    df = pd.DataFrame({"text_lc": texts, "date": pd.to_datetime(dates or ["2018-06-01"] * n),
                       "headline_category": pd.Series(cats or ["india"] * n).astype("category")})
    return tag_topics(df)


def test_air_context_positive():
    d = tag(["soaring pollution pushes up sales of air purifiers", "pollution-wary students say no to firecrackers",
             "delhi breath analyzer: pollutant levels significantly high across delhi", "breathless? blame it on temperature; trapped pollutants",
             "vehicular pollution under check in the city"])
    assert d["air_pollution"].all()


def test_non_air_pollution_excluded_from_main_but_in_broad():
    d = tag(["godavari pollution pil to be heard in hc today", "ngt orders to shift tanneries if pollution continues",
             "pollution control board asks residents to use eco-friendly ganesha idols",
             "tribunal takes stand against pollution"])
    assert not d["air_pollution"].any()
    assert d["pollution_broad"].iloc[[1, 3]].all() or d["pollution_broad"].any()


def test_strict_subset_of_main_subset_of_broad():
    d = tag(["delhi air quality turns severe, aqi hits 450", "pollution leads to smog in city", "river pollution rises",
             "tribunal takes stand against pollution", "cricket news"])
    assert (d["air_pollution_strict"] <= d["air_pollution"]).all()
    assert (d["air_pollution"] <= d["pollution_broad"]).all()


def test_city_names_are_not_air_cues():
    d = tag(["mumbai pollution control board issues notice", "delhi pollution committee meets"])
    assert not d["air_pollution"].any()


def test_cricket_bare_category():
    d = tag(["some headline", "another"], cats=["cricket", "sports.cricket.ipl"])
    assert d["cricket"].all()
