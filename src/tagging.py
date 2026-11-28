import re, pandas as pd, numpy as np
from tqdm import tqdm

AIR_STRONG = re.compile(r"\b(?:air pollution|air quality|aqi|smog|pm ?2\.5|pm ?10|particulate matter|stubble burning|crop burning|toxic air|polluted air|air pollutants?|odd[- ]even)\b", re.I)
AIR_EXCL = re.compile(r"\b(?:noise|sound|water|river|plastic|marine|light|soil|ganga|yamuna|sea|beach)\b[\w\s-]{0,15}pollut", re.I)
WATER = re.compile(r"\b(?:water (?:crisis|shortage|scarcity|woes|famine|problem|cuts?)|acute water|drinking water (?:crisis|shortage|problem)|drought(?:s|-hit|-prone)?|groundwater (?:depletion|crisis|level)|ground water (?:depletion|level)|water table|water tankers?|parched|dry taps?|day zero|dams? levels?|reservoir levels?|jal sankat)\b", re.I)
FARMER = re.compile(r"\b(?:farmers?'? suicides?|farmer suicides?|suicides? by farmers|agrarian (?:crisis|distress)|farm(?:ers?'?)? (?:distress|crisis)|crop (?:loss(?:es)?|damage|failure)|loan waivers?|farm loan(?:s| waivers?)?|debt-ridden farmers?|indebted farmers?|farmers?'? protests?|farmers?'? agitation|kisan (?:march|andolan|protest)|minimum support price|msp)\b", re.I)
CRICKET_TXT = re.compile(r"\b(?:cricket|ipl|bcci|test match|odis?|t20s?|wickets?|batsm[ae]n|bowlers?|ranji|icc)\b", re.I)
BOLLYWOOD_TXT = re.compile(r"\b(?:bollywood|box office|salman khan|shah rukh|aamir khan|akshay kumar|amitabh bachchan|deepika padukone|katrina kaif|kareena kapoor|priyanka chopra|ranveer singh|alia bhatt)\b", re.I)
COVID_UNAMB = re.compile(r"\b(?:covid|covid-?19|coronavirus|corona virus|sars-cov-2|social distancing|containment zones?|janta curfew|janata curfew|wuhan virus|ppe kits?)\b", re.I)
COVID_AMB = re.compile(r"\b(?:lockdown|quarantine|pandemic|n95)\b", re.I)

def tag_topics(df):
    t = df["text_lc"]
    air_strong = t.str.contains(AIR_STRONG, regex=True, na=False)
    weak = t.str.contains(r"\bpollution\b|\bpollutants?\b", regex=True, na=False)
    weak = weak & ~t.str.contains(AIR_EXCL, regex=True, na=False)
    weak = weak & ~t.str.contains(r"water pollution|noise pollution|river pollution", regex=True, na=False)
    df["air_pollution"] = air_strong | weak
    df["air_pollution_strict"] = air_strong
    df["water_crisis"] = t.str.contains(WATER, regex=True, na=False)
    df["water_broad"] = t.str.contains(r"\bwater\b", regex=True, na=False)
    df["farmer_distress"] = t.str.contains(FARMER, regex=True, na=False)
    df["farmer_broad"] = t.str.contains(r"\bfarmers?\b|\bkisan\b", regex=True, na=False)
    # cricket
    cat = df["headline_category"].astype(str)
    cricket = cat.str.startswith("sports.cricket") | t.str.contains(CRICKET_TXT, regex=True, na=False)
    df["cricket"] = cricket
    bolly = cat.str.contains("bollywood", regex=True, na=False) | t.str.contains(BOLLYWOOD_TXT, regex=True, na=False)
    df["bollywood"] = bolly
    # covid
    unamb = t.str.contains(COVID_UNAMB, regex=True, na=False)
    amb = t.str.contains(COVID_AMB, regex=True, na=False)
    date = df["date"] if "date" in df.columns else pd.to_datetime(df["ym"])
    date_gated = (date >= pd.Timestamp("2020-01-20")) & amb
    df["covid"] = unamb | date_gated
    df["covid_broad"] = unamb | (t.str.contains(r"\b(?:hotspots?|migrant workers?)\b", regex=True, na=False) & (date >= pd.Timestamp("2020-01-20")))
    return df
