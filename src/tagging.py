"""Keyword tagging of headlines.

CHANGELOG
- v1: initial rules.
- v2 (after a headline-level precision audit, NOT after looking at trend/city results):
  * cricket: the data also has a bare category 'cricket' (about 5.5k headlines) that v1 missed.
  * air_pollution: in v1 about 58% of matches came from the bare word 'pollution' alone and many were water/industrial
    pollution. The main tag now needs explicit air terms, or 'pollution/pollutants' together with an air-context word.
    The v1 definition is kept as `pollution_broad`, and `air_pollution_strict` (explicit air terms only) is unchanged.
    The rule is deliberately city-neutral (no city names as cues), so the tag cannot build the Delhi finding in.
"""
import re
import pandas as pd

AIR_STRONG = re.compile(r"\b(?:air pollution|air quality|aqi|smog|pm ?2\.5|pm ?10|particulate matter|stubble burning|crop burning|toxic air|polluted air|air pollutants?|odd[- ]even)\b", re.I)
AIR_EXCL = re.compile(r"\b(?:noise|sound|water|river|plastic|marine|light|soil|ganga|yamuna|sea|beach)\b[\w\s-]{0,15}pollut", re.I)
# air-context words that make a bare 'pollution' headline an air-pollution headline
AIR_CONTEXT = re.compile(r"\b(?:air|breath\w*|smog|haze|vehicular|vehicles?|emissions?|exhaust|dust|purifiers?|firecrackers?|crackers?|diwali|burning|toxic|fumes?|respiratory|asthma|lungs?|particulates?|smoke|smoky|aqi)\b", re.I)
# contexts that mean the pollution is not (only) air
NONAIR_CONTEXT = re.compile(r"\b(?:rivers?|lakes?|ponds?|ganga|ganges|yamuna|godavari|krishna|cauvery|sea|marine|beach|groundwater|water|effluents?|sewage|drains?|tanner(?:y|ies)|idols?|immersion|plastic|soil|noise|sound)\b", re.I)
WEAK_POLL = re.compile(r"\bpollution\b|\bpollutants?\b", re.I)
WATER = re.compile(r"\b(?:water (?:crisis|shortage|scarcity|woes|famine|problem|cuts?)|acute water|drinking water (?:crisis|shortage|problem)|drought(?:s|-hit|-prone)?|groundwater (?:depletion|crisis|level)|ground water (?:depletion|level)|water table|water tankers?|parched|dry taps?|day zero|dams? levels?|reservoir levels?|jal sankat)\b", re.I)
FARMER = re.compile(r"\b(?:farmers?'? suicides?|farmer suicides?|suicides? by farmers|agrarian (?:crisis|distress)|farm(?:ers?'?)? (?:distress|crisis)|crop (?:loss(?:es)?|damage|failure)|loan waivers?|farm loan(?:s| waivers?)?|debt-ridden farmers?|indebted farmers?|farmers?'? protests?|farmers?'? agitation|kisan (?:march|andolan|protest)|minimum support price|msp)\b", re.I)
CRICKET_TXT = re.compile(r"\b(?:cricket|ipl|bcci|test match|odis?|t20s?|wickets?|batsm[ae]n|bowlers?|ranji|icc)\b", re.I)
BOLLYWOOD_TXT = re.compile(r"\b(?:bollywood|box office|salman khan|shah rukh|aamir khan|akshay kumar|amitabh bachchan|deepika padukone|katrina kaif|kareena kapoor|priyanka chopra|ranveer singh|alia bhatt)\b", re.I)
COVID_UNAMB = re.compile(r"\b(?:covid|covid-?19|coronavirus|corona virus|sars-cov-2|social distancing|containment zones?|janta curfew|janata curfew|wuhan virus|ppe kits?)\b", re.I)
COVID_AMB = re.compile(r"\b(?:lockdown|quarantine|pandemic|n95)\b", re.I)


def tag_topics(df):
    t = df["text_lc"]
    has = lambda pat: t.str.contains(pat, regex=True, na=False).to_numpy(dtype=bool)
    air_strong = has(AIR_STRONG)
    weak = has(WEAK_POLL)
    old_excl = has(AIR_EXCL) | has(r"water pollution|noise pollution|river pollution")
    df["air_pollution_strict"] = air_strong
    df["pollution_broad"] = air_strong | (weak & ~old_excl)                       # v1 definition
    air_ctx = weak & has(AIR_CONTEXT) & ~has(NONAIR_CONTEXT) & ~old_excl
    df["air_pollution"] = air_strong | air_ctx                                     # v2 main definition
    df["water_crisis"] = has(WATER)
    df["water_broad"] = has(r"\bwater\b")
    df["farmer_distress"] = has(FARMER)
    df["farmer_broad"] = has(r"\bfarmers?\b|\bkisan\b")
    cat = df["headline_category"].astype(str)
    df["cricket"] = (cat.str.startswith("sports.cricket") | cat.eq("cricket") | cat.str.startswith("cricket.")).to_numpy(dtype=bool) | has(CRICKET_TXT)
    df["bollywood"] = cat.str.contains("bollywood", regex=True, na=False).to_numpy(dtype=bool) | has(BOLLYWOOD_TXT)
    unamb = has(COVID_UNAMB)
    amb = has(COVID_AMB)
    date = df["date"] if "date" in df.columns else pd.to_datetime(df["ym"])
    after = (date >= pd.Timestamp("2020-01-20")).to_numpy(dtype=bool)
    df["covid"] = unamb | (after & amb)
    df["covid_broad"] = unamb | (has(r"\b(?:hotspots?|migrant workers?)\b") & after)
    return df
