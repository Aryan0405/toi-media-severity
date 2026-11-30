# Does Indian media attention follow real-world severity?

_This README is generated from `outputs/results.json` by `python -m src.make_readme`; every number below comes from that file._

**Question.** Using about 3.3 million Times of India (TOI) headlines (2001 to mid-2020) and CPCB city-day AQI (2015 to mid-2020): does coverage of public problems (air pollution, water crisis, farmer distress) track how bad things are, and are some cities and issues systematically neglected?

## TL;DR

- **Trends.** In the archive's stable window (2011-2019) the share of headlines on air pollution and farmer distress rose clearly, while cricket and Bollywood shares showed no detectable trend. Air pollution went from 0.2 to 3.6 headlines per 1,000 (2011 to 2019).
- **Tracking severity.** Across 19 cities, air-pollution coverage rises with measured AQI (Spearman rho = 0.73); within cities, day-to-day coverage rises with AQI.
- **Delhi.** On the city-desk measure Delhi gets 2.1x the pollution coverage the other cities' pattern predicts (clearly above expectation; 95% CI 1.1 to 5.2); on the mention-based measure the gap is not distinguishable from zero (1.1x, CI 0.8 to 2.5), and its neighbour Gurugram gets about as much per desk headline.
- **Neglect.** Brajrajnagar, Jorapokhar and Talcher have high AQI but almost no TOI headlines naming them (no city desk; coverage may appear under district names).
- **COVID.** COVID took 21% of headlines in March-June 2020, with clear drops in cricket, bollywood and water crisis.

**Important caveat:** the headline archive is a fixed-size daily sample, so all shares are relative (see below).

## Read this first: the archive is not a consistent sample

Headlines per day in the dataset vary by year. Early years have few and erratic headlines. From 2011 the archive sits at a hard cap of about 690 headlines a day, and from 2019 at about 500. Trends before the stable window mostly reflect how the dataset was assembled (for example, categories appearing in the feed), so **the main analysis uses only the stable window**, and earlier years are shown greyed out.

| Year | Mean headlines/day | Min | Max | Regime |
|---|---|---|---|---|
| 2001 | 177 | 1 | 585 | thin/variable archive |
| 2002 | 316 | 66 | 597 | thin/variable archive |
| 2003 | 273 | 151 | 425 | thin/variable archive |
| 2004 | 182 | 32 | 366 | thin/variable archive |
| 2005 | 134 | 48 | 236 | thin/variable archive |
| 2006 | 171 | 57 | 266 | thin/variable archive |
| 2007 | 238 | 89 | 510 | thin/variable archive |
| 2008 | 350 | 149 | 579 | thin/variable archive |
| 2009 | 565 | 247 | 700 | thin/variable archive |
| 2010 | 448 | 190 | 694 | thin/variable archive |
| 2011 | 665 | 314 | 700 | stable cap |
| 2012 | 694 | 427 | 700 | stable cap |
| 2013 | 696 | 448 | 700 | stable cap |
| 2014 | 697 | 589 | 706 | stable cap |
| 2015 | 698 | 663 | 700 | stable cap |
| 2016 | 699 | 498 | 700 | stable cap |
| 2017 | 697 | 84 | 700 | stable cap |
| 2018 | 697 | 498 | 701 | stable cap |
| 2019 | 499 | 495 | 500 | stable cap |
| 2020 | 499 | 492 | 500 | stable cap |

![volume](outputs/figures/fig_q1_volume_regimes.png)

Because the daily volume is nearly fixed, shares are compositional: one topic can only gain share if others lose it.

## Headline findings

### 1. Air pollution and farmer distress took a growing share of headlines (2011-2019)

| Topic | Change per year | 95% CI | Share per 1,000 headlines, first to last year | Verdict |
|---|---|---|---|---|
| Air pollution | +39.5% | +29.6% to +50.2% | 0.21 to 3.65 | clear rise |
| Water crisis | +4.3% | -4.8% to +14.3% | 1.15 to 2.73 | no detectable trend |
| Farmer distress | +22.1% | +12.5% to +32.6% | 0.41 to 1.40 | clear rise |
| Cricket | +5.0% | -4.2% to +15.0% | 11.77 to 11.32 | no detectable trend |
| Bollywood | +3.5% | -4.0% to +11.7% | 33.01 to 27.88 | no detectable trend |

Poisson model on monthly counts with total-headline exposure, month-of-year effects, and standard errors clustered by year (few clusters, so intervals are approximate).

Robustness: leaving out 2019 (when the daily cap changed) gives rates of air pollution 42.0%/yr, farmer distress 27.3%/yr, water crisis 3.8%/yr; the 2018 to 2019 change is an ordinary year-on-year move for every topic (rank of the change among year-on-year moves: air pollution 4/8, water crisis 5/8, farmer distress 6/8, cricket 6/8, bollywood 6/8); re-weighting to a fixed category mix leaves the air-pollution picture essentially unchanged (raw 0.21 to 3.65 per 1,000; adjusted 0.24 to 3.24); explicit-air-terms-only gives 43.0%/yr; the broad tag (any 'pollution', including water and industrial) gives 26.3%/yr.

![trends](outputs/figures/fig_q1_trends_monthly.png)

![issues vs entertainment](outputs/figures/fig_q1_issues_vs_entertainment.png)

Coverage is episodic. The busiest months by topic (sample headlines for each are in `outputs/tables/q1_peak_months.csv`): air pollution 2019-11, 2017-11, 2018-11, 2019-10, 2016-11; water crisis 2016-04, 2016-05, 2019-05, 2019-06, 2012-08; farmer distress 2017-06, 2018-12, 2015-04, 2017-07, 2017-12. Reading the sample headlines stored for each peak month links them to named episodes (Delhi smog seasons and odd-even, drought relief, Chennai's 2019 water crisis, farm-loan waivers and farmer protests). This repo has no severity benchmark for water or farmer distress, so it can show *trends and bursts* for them, not whether they track severity.

### 2. Pollution coverage tracks measured AQI, across cities and over time

- Across 19 cities, city-desk pollution share vs mean AQI: Spearman rho = 0.73 (p < 0.001); 22 cities on the mention-based measure: rho = 0.63 (p = 0.002). Small n, so treat as indicative.
- Within cities on a daily basis (city, month and weekday effects), a 1% rise in 3-day AQI goes with a 1.24% change in pollution coverage (95% CI 1.03 to 1.44).
- Delhi's monthly AQI and pollution coverage correlate at rho = 0.59 over 66 months (smog season is visible in the series).
- Ahmedabad is excluded from these results because its AQI series is implausible (many values above the index maximum of 500); including it lowers the cross-city rho to 0.65.
- Sensitivity to the pollution tag definition (city-desk measure): explicit-air-terms-only tag: rho = 0.76, Delhi observed/expected = 2.4x; broad tag (any 'pollution'): rho = 0.63, Delhi observed/expected = 1.7x.

![scatter](outputs/figures/fig_q2_scatter_city.png)

![delhi monthly](outputs/figures/fig_q2_delhi_monthly.png)

### 3. Delhi gets clearly more pollution coverage than its AQI predicts on the city-desk measure, but not on the mention-based measure; Gurugram's coverage is similar to Delhi's; some polluted places are almost never named

- City-desk measure: Delhi has 2.1x the pollution coverage predicted from the other cities (95% CI 1.1 to 5.2); leaving out any one city moves this between 1.4x and 3.6x (most influential: Gurugram).
- Mention-based measure: 1.1x (95% CI 0.8 to 2.5).
- Against the similarly polluted cities (Gurugram, Lucknow, Patna), Delhi's coverage per 1,000 headlines is 3.1x the peer median (95% CI 1.2 to 5.2; the CI resamples only the few peers).
- Gurugram (same region) gets 13.0 pollution headlines per 1,000 desk headlines vs Delhi's 15.5, so the effect looks like national-capital-region attention, not Delhi alone.
- Delhi's coverage responds to AQI changes about as strongly as other cities' (interaction IRR 0.94, 95% CI 0.83 to 1.07).
- On days in the same AQI band, Delhi's desk carries more pollution coverage than other city desks in: Satisfactory (51-100) (3.5x); Moderate (101-200) (2.4x); Poor (201-300) (2.0x); Very Poor (301-400) (1.9x); Severe (401+) (3.1x).
- **Near-silence:** Brajrajnagar (mean AQI 147, 0 mentions), Jorapokhar (mean AQI 162, 0 mentions), Talcher (mean AQI 172, 5 mentions). These industrial towns have no TOI city desk and are almost never named in headlines in the years with AQI data. Caveat: coverage may appear under district names rather than the town's name.
- **Coverage gap candidates (below expected on both measures, top-third AQI, 3+ city-years):** Lucknow (observed/expected 0.52 and 0.62).

![bands](outputs/figures/fig_q2_band_response.png)

![city responsiveness](outputs/figures/fig_q2_city_irr_forest.png)

### 4. COVID displaced cricket, bollywood and water crisis, and pollution coverage stayed in line with the cleaner air

- COVID-tagged headlines were 21.3% of all headlines in March-June 2020 (peak week starting 2020-03-16: 29.8%).
- Cricket: 93% fewer headlines per day (95% CI of the ratio 0.04 to 0.10; displaced (fewer)).
- Bollywood: 52% fewer headlines per day (95% CI of the ratio 0.41 to 0.55; displaced (fewer)).
- Air pollution: 2% more headlines per day (95% CI of the ratio 0.66 to 1.56; no detectable change).
- Water crisis: 77% fewer headlines per day (95% CI of the ratio 0.17 to 0.29; displaced (fewer)).
- Farmer distress: 31% fewer headlines per day (95% CI of the ratio 0.47 to 1.00; no detectable change).
- Delhi pollution coverage in March-June 2020 was 1.62x what the pre-COVID relationship with AQI predicts from actual (lockdown-lowered) AQI (Poisson interval 0.86 to 2.77). A ratio near 1 means coverage followed reality rather than being crowded out.
- Against the 2015-2019 history for the same month, unusual shares (|z| > 2): farmer distress in month 5 (z = -4.3), cricket in month 3 (z = -2.3), cricket in month 4 (z = -11.6), cricket in month 5 (z = -4.2), bollywood in month 5 (z = -4.2), bollywood in month 6 (z = -5.0). These z-scores rest on only five prior values, so treat them as rough flags.
- The water-crisis drop is measured against 2019, which contained a major water-crisis episode (a high baseline); against the 2015-2019 same-month history the 2020 level was within normal variation.
- Total headlines per day were essentially unchanged against 2019 (499 vs 499 per day), so COVID's share had to come from other topics by construction. Some drops are real-world (matches cancelled, films not shot), not editorial choices.

![displacement](outputs/figures/fig_q3_displacement_bars.png)

![expected vs actual](outputs/figures/fig_q3_pollution_expected_vs_actual.png)

## Method

- **Data:** TOI headlines (Harvard Dataverse, doi 10.7910/DVN/DPQMQH; columns publish_date, headline_category, headline_text) and CPCB city-day AQI (Kaggle copy, `city_day.csv`).
- **Topic tags:** keyword/regex rules in `src/tagging.py` with positive and negative unit tests. *Air pollution* = explicit air terms (air quality, AQI, smog, PM2.5, stubble burning, ...) or the word pollution/pollutants together with an air-context word (air, breath, vehicle, emissions, dust, firecrackers, ...), excluding water, river, noise and similar contexts; the rule uses no city names, so it cannot build in a Delhi effect. A headline audit showed the first version (any 'pollution') was too loose, so it is kept as `pollution_broad`, an explicit-terms-only `air_pollution_strict` is also kept, and trends and city results are reported under all three. COVID words that also meant other things before 2020 (lockdown, quarantine, pandemic) are date-gated.
- **Severity:** AQI capped at 500; city-years need 150 valid days (90 for 2020). Cities with more than 5% of days above 500 before capping are excluded.
- **Attention:** (A) pollution headlines in a city's own TOI supplement per 1,000 supplement headlines; (B) pollution headlines naming the city per 1,000 headlines naming it. Both are counted only on days with valid AQI.
- **Models:** Poisson regressions with exposure offsets implemented in plain numpy (`src/poisson.py`), cluster-robust standard errors, city-level bootstraps. COVID displacement uses day-level bootstraps against the same window in 2019 and a month-by-month z-score against 2015-2019.

## Limitations

- **The archive is a fixed-size daily sample with regime changes** (see above). Shares are relative, pre-2011 trends are not comparable, and how the daily sample was chosen is unknown.
- **Keyword tagging** misses and mislabels headlines. A first audit found the original air-pollution rule too loose, so it was tightened (the original is a robustness check). Precision from 350 hand-labelled headlines (annotator: Claude (AI), single pass): air-pollution main tag 98% (95% CI 95% to 100%); water-crisis tag 88% (95% CI 80% to 93%); farmer-distress tag 89% (95% CI 81% to 94%). Roughly 79% of the air-pollution headlines that contain pollution words are captured by the main tag (point estimate). One annotator is not an independent check; re-labelling a subset by a second person is recommended.
- **Headlines are not articles:** no information on prominence, depth or page placement; one English-language, urban-skewed outlet.
- **AQI data:** monitor-based, unbalanced across cities (many start in 2018 or later), gappy, capped at 500, and an index rather than a health outcome. The Kaggle copy passed internal sanity checks but was not verified against CPCB. Ahmedabad has an implausible series and is excluded.
- **Small samples:** about 20 cities and few years per city. Cluster-robust intervals with few clusters are approximate. Many results are indicative, not conclusive.
- **Severity data exist only for air pollution.** Water and farmer-distress coverage are described (trends, bursts) but not tested against real severity; adding IMD rainfall or NCRB farmer-suicide data would allow that.
- **City desks are an editorial choice:** a city with no TOI supplement is 'neglected' partly by construction. Delhi's higher coverage may reflect legitimate newsworthiness (national audience, policy action, population exposed), so 'gap' describes a difference, not proof of bias.
- **COVID window is four months** and confounded by real-world effects (cancelled sport and films, emptier roads and cleaner air).
- Associations only; no causal claims.

## Reproduce

```bash
pip install -r requirements.txt
# put india-news-headlines.csv and city_day.csv in data/raw/
python run_all.py            # load, tag, aggregate, Q1-Q3, export app data
python -m src.make_readme    # regenerate this README
streamlit run app.py         # interactive explorer
python -m pytest -q
```

## Data and licence

Headlines: Kulkarni, R. (2020), *Times of India News Headlines*, Harvard Dataverse, doi:10.7910/DVN/DPQMQH (CC0). AQI: Kaggle copy of CPCB city-day data (see the dataset page for its terms; the raw files are not redistributed here). Code: MIT.
