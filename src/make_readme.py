"""Generate README.md from outputs/results.json so that every number in the text comes from the analysis.

Wording is conditional on the numbers (direction, whether a CI excludes 1, ...), so re-running the pipeline
cannot leave stale claims behind. Edit this script (not README.md) to change the prose.
"""
import json
from pathlib import Path
from .config import ROOT

LABEL = {"air_pollution": "Air pollution", "water_crisis": "Water crisis", "farmer_distress": "Farmer distress",
         "cricket": "Cricket", "bollywood": "Bollywood"}


def g(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d


def f(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def pct(x, d=0):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def ci(lo, hi, d=2):
    return "n/a" if lo is None or hi is None else f"{lo:.{d}f} to {hi:.{d}f}"


def join_and(items):
    items = list(items)
    return items[0] if len(items) == 1 else (", ".join(items[:-1]) + " and " + items[-1] if items else "")


def spct(x, d=1):
    return "n/a" if x is None else f"{x * 100:+.{d}f}%"


def cap1(items):
    items = list(items)
    return [items[0]] + [x.lower() for x in items[1:]] if items else []


def fp(p):
    return "n/a" if p is None else ("< 0.001" if p < 0.001 else f"= {p:.3f}")


def more_fewer(ratio):
    """'X% fewer' / 'X% more' from a ratio (new/old)."""
    if ratio is None:
        return "n/a"
    return f"{abs(1 - ratio) * 100:.0f}% {'fewer' if ratio < 1 else 'more'}"


def trend_verdict(t):
    lo, hi = t.get("irr_lo95"), t.get("irr_hi95")
    if lo is None or hi is None:
        return "not estimated"
    return "clear rise" if lo > 1 else ("clear fall" if hi < 1 else "no detectable trend")


def build(results_path=None):
    rp = Path(results_path) if results_path else ROOT / "outputs" / "results.json"
    R = json.loads(rp.read_text())
    q1, q2, q3 = R.get("q1", {}), R.get("q2", {}), R.get("q3", {})
    L = []
    add = L.append

    # ------------------------------------------------------------------ facts
    win = g(q1, "regimes", "stable_window", default=[None, None])
    tr = g(q1, "trend_stable_window", default={})
    tr19 = g(q1, "trend_stable_window_excl_2019", default={})
    rising = [LABEL[t] for t in ["air_pollution", "water_crisis", "farmer_distress"] if trend_verdict(tr.get(t, {})) == "clear rise"]
    flat = [LABEL[t] for t in ["air_pollution", "water_crisis", "farmer_distress", "cricket", "bollywood"]
            if trend_verdict(tr.get(t, {})) == "no detectable trend"]
    cc = g(q2, "cross_city", "A_all", default={})
    ccb = g(q2, "cross_city", "B_all", default={})
    el = g(q2, "daily_panel", "elasticity_pooled", default={})
    exA = g(q2, "delhi_excess_A", default={})
    exB = g(q2, "delhi_excess_B", default={})
    peers = g(q2, "delhi_vs_peers_A", default={})
    gur = g(q2, "delhi_vs_gurugram_A", default={})
    inter = g(q2, "daily_panel", "delhi_interaction", default={})
    dm0 = g(q2, "delhi_monthly", "lag0", default={})
    flags = g(q2, "neglect_flags", default=[])
    susp = g(q2, "aqi_quality", "suspect_cities", default=[])
    cov = g(q3, "covid", default={})
    disp = {d["topic"]: d for d in g(q3, "displacement", default=[]) if d.get("baseline") == "2019"}
    pev = g(q3, "pollution_expected_vs_actual", "results", default={})
    vol = g(q1, "regimes", "by_year", default=[])

    def disp_txt(t):
        d = disp.get(t)
        if not d:
            return "n/a"
        return f"{more_fewer(d['ratio_per_day'])} headlines per day (95% CI of the ratio {ci(d['ratio_lo95'], d['ratio_hi95'])}; {d['verdict']})"

    pre = [v for v in vol if v.get("regime") == "stable cap" and v["year"] < 2019]
    post_ = [v for v in vol if v.get("regime") == "stable cap" and v["year"] >= 2019]
    thin = [v for v in vol if v.get("regime") != "stable cap"]
    cap_pre = round(sum(v["mean_per_day"] for v in pre) / len(pre), -1) if pre else None
    cap_post = round(sum(v["mean_per_day"] for v in post_) / len(post_), -1) if post_ else None
    ent = {t: trend_verdict(tr.get(t, {})) for t in ["cricket", "bollywood"]}
    el_ok_ = el.get("beta") is not None and (el["beta"] - 1.96 * el["se"]) > 0
    cc_ok = cc.get("spearman_rho") is not None and cc["spearman_rho"] > 0.3 and (cc.get("spearman_p") or 1) < 0.05
    exA_ci = exA.get("ratio_ci95_bootstrap") or [None, None]
    exA_state = ("none" if exA.get("ratio_actual_over_predicted") is None else
                 "above" if (exA_ci[0] is not None and exA_ci[0] > 1) else
                 "uncertain_above" if exA["ratio_actual_over_predicted"] > 1 else "not_above")
    exB_ci = exB.get("ratio_ci95_bootstrap") or [None, None]
    exB_above = exB_ci[0] is not None and exB_ci[0] > 1
    sur_names = [x["aqi_city"] for x in flags if str(x.get("flag", "")).startswith("coverage surplus")]
    sil_names = [x["aqi_city"] for x in flags if str(x.get("flag", "")).startswith("near-silence")]
    fl = g(q1, "share_per1000_first_last", default={})
    gur_ratio = (gur["gurugram_per1000"] / gur["delhi_per1000"]) if gur and gur.get("delhi_per1000") else None
    gur_similar = gur_ratio is not None and gur_ratio >= 0.8
    displaced = [LABEL[t].lower() for t in ["cricket", "bollywood", "air_pollution", "water_crisis", "farmer_distress"]
                 if t in disp and disp[t]["verdict"].startswith("displaced")]
    nt = disp.get("n_total", {})
    pe_d = pev.get("Delhi", {})
    pe_ci = pe_d.get("ratio_ci95_poisson_actual_only") or [None, None]
    pe_state = ("none" if pe_d.get("ratio_actual_over_expected") is None else
                "in_line" if (pe_ci[0] is not None and pe_ci[0] <= 1 <= pe_ci[1]) else
                "below" if pe_d["ratio_actual_over_expected"] < 1 else "above")

    # ------------------------------------------------------------------ text
    add("# Does Indian media attention follow real-world severity?\n")
    add("_This README is generated from `outputs/results.json` by `python -m src.make_readme`; every number below comes from that file._\n")
    add("**Question.** Using about 3.3 million Times of India (TOI) headlines (2001 to mid-2020) and CPCB city-day AQI (2015 to mid-2020): does coverage of public problems "
        "(air pollution, water crisis, farmer distress) track how bad things are, and are some cities and issues systematically neglected?\n")

    add("## TL;DR\n")
    ent_txt = ("cricket and Bollywood shares showed no detectable trend" if all(v == "no detectable trend" for v in ent.values())
               else f"cricket: {ent['cricket']}; Bollywood: {ent['bollywood']}")
    tl = []
    if rising:
        t_ = f"**Trends.** In the archive's stable window ({win[0]}-{win[1]}) the share of headlines on {join_and(x.lower() for x in rising)} rose clearly, while {ent_txt}."
        if "air_pollution" in [k for k, v in tr.items() if trend_verdict(v) == "clear rise"] and fl.get("air_pollution"):
            a_ = fl["air_pollution"]
            t_ += f" Air pollution went from {f(a_['first'], 1)} to {f(a_['last'], 1)} headlines per 1,000 ({a_['first_year']} to {a_['last_year']})."
        tl.append(t_)
    else:
        tl.append(f"**Trends.** In the archive's stable window ({win[0]}-{win[1]}) no problem topic shows a clear rise in share ({ent_txt}).")
    if cc.get("spearman_rho") is not None:
        t_ = f"**Tracking severity.** Across {cc['n']} cities, air-pollution coverage {'rises with' if cc_ok else 'is not clearly related to'} measured AQI (Spearman rho = {f(cc['spearman_rho'])})"
        if el.get("beta") is not None:
            t_ += f"; within cities, day-to-day coverage {'rises with' if el_ok_ else 'is not clearly related to'} AQI"
        tl.append(t_ + ".")
    if exA_state != "none":
        verb = {"above": "clearly above expectation", "uncertain_above": "above expectation, although the interval includes no difference",
                "not_above": "not above expectation"}[exA_state]
        t_ = f"**Delhi.** On the city-desk measure Delhi gets {f(exA['ratio_actual_over_predicted'], 1)}x the pollution coverage the other cities' pattern predicts ({verb}; 95% CI {ci(exA_ci[0], exA_ci[1], 1)})"
        if exA_state in ("above", "uncertain_above") and exB.get("ratio_actual_over_predicted") is not None and not exB_above:
            t_ += f"; on the mention-based measure the gap is not distinguishable from zero ({f(exB['ratio_actual_over_predicted'], 1)}x, CI {ci(exB_ci[0], exB_ci[1], 1)})"
        if "Gurugram" in sur_names:
            t_ += ", and its neighbour Gurugram is also above expectation, so the gap looks regional rather than Delhi-only"
        elif gur_similar:
            t_ += ", and its neighbour Gurugram gets about as much per desk headline"
        tl.append(t_ + ".")
    if sil_names:
        tl.append(f"**Neglect.** {join_and(sil_names)} have high AQI but almost no TOI headlines naming them (no city desk; coverage may appear under district names).")
    if cov.get("share_per1000_mean_mar_jun") is not None:
        tl.append(f"**COVID.** COVID took {f(cov['share_per1000_mean_mar_jun'] / 10, 0)}% of headlines in March-June 2020" +
                  (f", with clear drops in {join_and(displaced)}" if displaced else ", without a clearly detectable drop in the tracked topics") + ".")
    for t_ in tl:
        add(f"- {t_}")
    add("\n**Important caveat:** the headline archive is a fixed-size daily sample, so all shares are relative (see below).\n")

    add("## Read this first: the archive is not a consistent sample\n")
    cap_txt = (f"From {win[0]} the archive sits at a hard cap of about {cap_pre:.0f} headlines a day" +
               (f", and from 2019 at about {cap_post:.0f}" if cap_post and abs(cap_post - cap_pre) > 0.1 * cap_pre else "")) if cap_pre else "Volume per day is not constant"
    add(f"Headlines per day in the dataset vary by year. " + ("Early years have few and erratic headlines. " if thin else "") + cap_txt + ". "
        "Trends before the stable window mostly reflect how the dataset was assembled (for example, categories appearing in the feed), "
        "so **the main analysis uses only the stable window**, and earlier years are shown greyed out.\n")
    if vol:
        add("| Year | Mean headlines/day | Min | Max | Regime |\n|---|---|---|---|---|")
        for v in vol:
            add(f"| {int(v['year'])} | {f(v['mean_per_day'], 0)} | {f(v['min'], 0)} | {f(v['max'], 0)} | {v['regime']} |")
        add("")
    add("![volume](outputs/figures/fig_q1_volume_regimes.png)\n")
    add("Because the daily volume is nearly fixed, shares are compositional: one topic can only gain share if others lose it.\n")

    add("## Headline findings\n")
    falling = [LABEL[t] for t in ["air_pollution", "water_crisis", "farmer_distress"] if trend_verdict(tr.get(t, {})) == "clear fall"]
    h1 = (f"{' and '.join(cap1(rising))} took a growing share of headlines ({win[0]}-{win[1]})" if rising else
          f"No problem topic shows a clear rise in headline share ({win[0]}-{win[1]})")
    if falling:
        h1 += f"; {' and '.join(cap1(falling))} fell"
    add(f"### 1. {h1}\n")
    add("| Topic | Change per year | 95% CI | Share per 1,000 headlines, first to last year | Verdict |\n|---|---|---|---|---|")
    for t in ["air_pollution", "water_crisis", "farmer_distress", "cricket", "bollywood"]:
        x = tr.get(t, {})
        if "irr_per_year" in x:
            fl_ = fl.get(t, {})
            share_txt = f"{f(fl_.get('first'), 2)} to {f(fl_.get('last'), 2)}" if fl_ else "n/a"
            add(f"| {LABEL[t]} | {spct(x['irr_per_year'] - 1)} | {spct(x['irr_lo95'] - 1)} to {spct(x['irr_hi95'] - 1)} | {share_txt} | {trend_verdict(x)} |")
    add("")
    add("Poisson model on monthly counts with total-headline exposure, month-of-year effects, and standard errors clustered by year (few clusters, so intervals are approximate).\n")
    rob = []
    if tr19:
        rob.append("leaving out 2019 (when the daily cap changed) gives rates of " +
                   ", ".join(f"{LABEL[t].lower()} {pct(tr19[t]['irr_per_year'] - 1, 1)}/yr" for t in ["air_pollution", "farmer_distress", "water_crisis"] if t in tr19))
    capb = {r["topic"]: r for r in g(q1, "cap_break_2019", "rows", default=[])}
    if capb:
        unusual = [LABEL[t].lower() for t, r in capb.items() if (r.get("rank_of_abs_change_among_yoy") or 99) <= 2]
        rob.append("the 2018 to 2019 change is " + ("an ordinary year-on-year move for every topic" if not unusual else
                   f"unusually large for {', '.join(unusual)}, so treat their 2019 values with care") + " (rank of the change among year-on-year moves: " +
                   ", ".join(f"{LABEL[t].lower()} {capb[t]['rank_of_abs_change_among_yoy']}/{capb[t]['n_yoy_changes']}" for t in capb) + ")")
    comp = g(q1, "composition_adjusted", "by_topic", default={})
    if comp.get("air_pollution"):
        a = comp["air_pollution"]
        r0, r1 = a["raw_first_last"]
        a0, a1 = a["adjusted_first_last"]
        same = r0 > 0 and a0 > 0 and 0.7 <= (a1 / a0) / (r1 / r0) <= 1.4
        rob.append(f"re-weighting to a fixed category mix {'leaves' if same else 'changes'} the air-pollution picture {'essentially unchanged' if same else ''}".strip() +
                   f" (raw {f(r0)} to {f(r1)} per 1,000; adjusted {f(a0)} to {f(a1)})")
    rv = g(q1, "trend_robustness_tag_variants", default={})
    if rv.get("air_pollution_strict", {}).get("irr_per_year"):
        rob.append(f"explicit-air-terms-only gives {pct(rv['air_pollution_strict']['irr_per_year'] - 1, 1)}/yr")
    if rv.get("pollution_broad", {}).get("irr_per_year"):
        rob.append(f"the broad tag (any 'pollution', including water and industrial) gives {pct(rv['pollution_broad']['irr_per_year'] - 1, 1)}/yr")
    if rob:
        add("Robustness: " + "; ".join(rob) + ".\n")
    add("![trends](outputs/figures/fig_q1_trends_monthly.png)\n")
    add("![issues vs entertainment](outputs/figures/fig_q1_issues_vs_entertainment.png)\n")
    pm = g(q1, "peak_months", default=[])
    if pm:
        add("Coverage is episodic. The busiest months by topic (sample headlines for each are in `outputs/tables/q1_peak_months.csv`): " +
            "; ".join(f"{LABEL[t].lower()} " + ", ".join(x["month"] for x in pm if x["topic"] == t) for t in ["air_pollution", "water_crisis", "farmer_distress"]) +
            ". Reading the sample headlines stored for each peak month links them to named episodes (Delhi smog seasons and odd-even, drought relief, Chennai's 2019 water crisis, farm-loan waivers and farmer protests). This repo has no severity benchmark for water or farmer distress, so it can show *trends and bursts* for them, not whether they track severity.\n")

    el_ok = el.get("beta") is not None and (el["beta"] - 1.96 * el["se"]) > 0
    if cc_ok and el_ok:
        h2 = "Pollution coverage tracks measured AQI, across cities and over time"
    elif cc_ok or el_ok:
        h2 = "Pollution coverage tracks measured AQI in some comparisons but not all"
    else:
        h2 = "Evidence that pollution coverage tracks measured AQI is weak"
    add(f"### 2. {h2}\n")
    pts = []
    if cc.get("spearman_rho") is not None:
        pts.append(f"Across {cc['n']} cities, city-desk pollution share vs mean AQI: Spearman rho = {f(cc['spearman_rho'])} (p {fp(cc.get('spearman_p'))}); "
                   f"{ccb['n']} cities on the mention-based measure: rho = {f(ccb.get('spearman_rho'))} (p {fp(ccb.get('spearman_p'))}). Small n, so treat as indicative.")
    if el.get("beta") is not None:
        pts.append(f"Within cities on a daily basis (city, month and weekday effects), a 1% rise in 3-day AQI goes with a {f(el['beta'])}% change in pollution coverage (95% CI {f(el['beta'] - 1.96 * el['se'])} to {f(el['beta'] + 1.96 * el['se'])}).")
    if dm0.get("spearman_rho") is not None:
        pts.append(f"Delhi's monthly AQI and pollution coverage correlate at rho = {f(dm0['spearman_rho'])} over {dm0['n_months']} months (smog season is visible in the series).")
    if susp:
        sens = g(q2, "cross_city_sensitivity_incl_suspect", "A_all", default={})
        pts.append(f"{', '.join(susp)} is excluded from these results because its AQI series is implausible (many values above the index maximum of 500); including it lowers the cross-city rho to {f(sens.get('spearman_rho'))}.")
    ts = g(q2, "tag_sensitivity", default={})
    if ts:
        bits = []
        for k_, lab in [("air_pollution_strict", "explicit-air-terms-only tag"), ("pollution_broad", "broad tag (any 'pollution')")]:
            e_ = ts.get(k_, {})
            rho_ = g(e_, "cross_city_A", "spearman_rho")
            if rho_ is not None:
                bits.append(f"{lab}: rho = {f(rho_)}, Delhi observed/expected = {f(e_.get('delhi_ratio_actual_over_predicted'), 1)}x")
        if bits:
            pts.append("Sensitivity to the pollution tag definition (city-desk measure): " + "; ".join(bits) + ".")
    for p_ in pts:
        add(f"- {p_}")
    add("\n![scatter](outputs/figures/fig_q2_scatter_city.png)\n")
    add("![delhi monthly](outputs/figures/fig_q2_delhi_monthly.png)\n")

    sil_ = [x for x in flags if str(x.get("flag", "")).startswith("near-silence")]
    h3 = {"above": "Delhi gets clearly more pollution coverage than its AQI predicts",
          "uncertain_above": "Delhi gets more pollution coverage than its AQI predicts, but the size of the gap is uncertain",
          "not_above": "Delhi's pollution coverage is in line with its AQI",
          "none": "Delhi comparison not available"}[exA_state]
    if exA_state in ("above", "uncertain_above") and exB.get("ratio_actual_over_predicted") is not None and not exB_above:
        h3 += (" on the city-desk measure, but not on the mention-based measure" if exA_state == "above" else
               " on the city-desk measure; on the mention-based measure the gap is not distinguishable from zero")
    if "Gurugram" in sur_names:
        h3 += "; its neighbour Gurugram is also above expectation"
    elif gur_similar:
        h3 += "; Gurugram's coverage is similar to Delhi's"
    if sil_:
        h3 += "; some polluted places are almost never named"
    add(f"### 3. {h3}\n")
    pts = []
    if exA.get("ratio_actual_over_predicted") is not None:
        loo = exA.get("leave_one_city_out", {})
        pts.append(f"City-desk measure: Delhi has {f(exA['ratio_actual_over_predicted'], 1)}x the pollution coverage predicted from the other cities (95% CI {ci(*(exA.get('ratio_ci95_bootstrap') or [None, None]), 1)}); "
                   f"leaving out any one city moves this between {f(loo.get('min'), 1)}x and {f(loo.get('max'), 1)}x (most influential: {loo.get('most_influential_city', 'n/a')}).")
    if exB.get("ratio_actual_over_predicted") is not None:
        pts.append(f"Mention-based measure: {f(exB['ratio_actual_over_predicted'], 1)}x (95% CI {ci(*(exB.get('ratio_ci95_bootstrap') or [None, None]), 1)}).")
    if peers.get("ratio") is not None:
        pts.append(f"Against the similarly polluted cities ({', '.join(peers.get('peers', []))}), Delhi's coverage per 1,000 headlines is {f(peers['ratio'], 1)}x the peer median (95% CI {ci(*(peers.get('ratio_ci95') or [None, None]), 1)}; the CI resamples only the few peers).")
    if gur:
        pts.append(f"Gurugram (same region) gets {f(gur['gurugram_per1000'], 1)} pollution headlines per 1,000 desk headlines vs Delhi's {f(gur['delhi_per1000'], 1)}" +
                   (", so the effect looks like national-capital-region attention, not Delhi alone." if gur_similar else "."))
    if inter.get("irr") is not None:
        inc1 = inter.get("irr_lo") is not None and inter["irr_lo"] <= 1 <= inter["irr_hi"]
        pts.append(f"Delhi's coverage responds to AQI changes {'about as strongly as' if inc1 else ('more strongly than' if inter['irr'] > 1 else 'less strongly than')} other cities' "
                   f"(interaction IRR {f(inter['irr'])}, 95% CI {ci(inter.get('irr_lo'), inter.get('irr_hi'))}).")
    wb = [w for w in g(q2, "within_band_delhi_vs_others", default=[]) if w.get("ratio_ci95") and w["ratio_ci95"][0] > 1]
    if wb:
        pts.append("On days in the same AQI band, Delhi's desk carries more pollution coverage than other city desks in: " +
                   "; ".join(f"{w['band']} ({f(w['ratio'], 1)}x)" for w in wb) + ".")
    for p_ in pts:
        add(f"- {p_}")
    sil = [x for x in flags if str(x.get("flag", "")).startswith("near-silence")]
    gap = [x for x in flags if str(x.get("flag", "")).startswith("coverage gap")]
    sur = [x for x in flags if str(x.get("flag", "")).startswith("coverage surplus")]
    if sil:
        add("- **Near-silence:** " + ", ".join(f"{x['aqi_city']} (mean AQI {f(x['mean_aqi'], 0)}, {int(x['B_men'])} mentions)" for x in sil) +
            ". These industrial towns have no TOI city desk and are almost never named in headlines in the years with AQI data. Caveat: coverage may appear under district names rather than the town's name.")
    if gap:
        add("- **Coverage gap candidates (below expected on both measures, top-third AQI, 3+ city-years):** " + ", ".join(f"{x['aqi_city']} (observed/expected {f(x['ratioA'])} and {f(x['ratioB'])})" for x in gap) + ".")
    if sur:
        add("- **Coverage surplus:** " + ", ".join(f"{x['aqi_city']}" for x in sur) + ".")
    add("\n![bands](outputs/figures/fig_q2_band_response.png)\n")
    add("![city responsiveness](outputs/figures/fig_q2_city_irr_forest.png)\n")

    h4 = (f"COVID displaced {join_and(displaced)}" if displaced else "No tracked topic shows clear displacement by COVID")
    h4 += {"in_line": ", and pollution coverage stayed in line with the cleaner air",
           "below": ", and pollution coverage fell by more than the cleaner air explains",
           "above": ", and pollution coverage stayed higher than the cleaner air would predict", "none": ""}[pe_state]
    add(f"### 4. {h4}\n")
    pts = []
    if cov.get("share_per1000_mean_mar_jun") is not None:
        pts.append(f"COVID-tagged headlines were {f(cov['share_per1000_mean_mar_jun'] / 10, 1)}% of all headlines in March-June 2020 (peak week starting {cov.get('peak_week_start')}: {f(cov.get('peak_week_share_per1000', 0) / 10, 1)}%).")
    for t in ["cricket", "bollywood", "air_pollution", "water_crisis", "farmer_distress"]:
        if t in disp:
            pts.append(f"{LABEL[t]}: {disp_txt(t)}.")
    d_ = pev.get("Delhi")
    if d_ and d_.get("ratio_actual_over_expected") is not None:
        pts.append(f"Delhi pollution coverage in March-June 2020 was {f(d_['ratio_actual_over_expected'])}x what the pre-COVID relationship with AQI predicts from actual (lockdown-lowered) AQI "
                   f"(Poisson interval {ci(*(d_.get('ratio_ci95_poisson_actual_only') or [None, None]))}). A ratio near 1 means coverage followed reality rather than being crowded out.")
    zs = g(q3, "zscores", default=[])
    if zs:
        fl_z = [z for z in zs if z.get("flag") != "within"]
        pts.append(("Against the 2015-2019 history for the same month, unusual shares (|z| > 2): " +
                    ", ".join(f"{LABEL.get(z['topic'], z['topic']).lower()} in month {z['month']} (z = {f(z['z'], 1)})" for z in fl_z) +
                    ". These z-scores rest on only five prior values, so treat them as rough flags.") if fl_z else
                   "All tracked topics were within normal variation (|z| < 2) in March-June 2020 against the 2015-2019 history for the same month.")
    wz = [z for z in zs if z.get("topic") == "water_crisis"]
    if "water_crisis" in [t for t, d_ in disp.items() if d_["verdict"].startswith("displaced")] and wz and all(z["flag"] == "within" for z in wz) \
            and any(str(x["month"]).startswith("2019") for x in pm if x["topic"] == "water_crisis"):
        pts.append("The water-crisis drop is measured against 2019, which contained a major water-crisis episode (a high baseline); against the 2015-2019 same-month history the 2020 level was within normal variation.")
    for p_ in pts:
        add(f"- {p_}")
    add(f"- Total headlines per day were {more_fewer(nt.get('ratio_per_day')) if nt and abs(1 - nt.get('ratio_per_day', 1)) >= 0.1 else 'essentially unchanged'} against 2019 "
        f"({f(nt.get('per_day_post'), 0)} vs {f(nt.get('per_day_base'), 0)} per day), so COVID's share had to come from other topics by construction. Some drops are real-world (matches cancelled, films not shot), not editorial choices.")
    add("\n![displacement](outputs/figures/fig_q3_displacement_bars.png)\n")
    add("![expected vs actual](outputs/figures/fig_q3_pollution_expected_vs_actual.png)\n")

    add("## Method\n")
    add("- **Data:** TOI headlines (Harvard Dataverse, doi 10.7910/DVN/DPQMQH; columns publish_date, headline_category, headline_text) and CPCB city-day AQI (Kaggle copy, `city_day.csv`).\n"
        "- **Topic tags:** keyword/regex rules in `src/tagging.py` with positive and negative unit tests. *Air pollution* = explicit air terms (air quality, AQI, smog, PM2.5, stubble burning, ...) or the word pollution/pollutants together with an air-context word (air, breath, vehicle, emissions, dust, firecrackers, ...), excluding water, river, noise and similar contexts; the rule uses no city names, so it cannot build in a Delhi effect. A headline audit showed the first version (any 'pollution') was too loose, so it is kept as `pollution_broad`, an explicit-terms-only `air_pollution_strict` is also kept, and trends and city results are reported under all three. COVID words that also meant other things before 2020 (lockdown, quarantine, pandemic) are date-gated.\n"
        "- **Severity:** AQI capped at 500; city-years need 150 valid days (90 for 2020). Cities with more than 5% of days above 500 before capping are excluded.\n"
        "- **Attention:** (A) pollution headlines in a city's own TOI supplement per 1,000 supplement headlines; (B) pollution headlines naming the city per 1,000 headlines naming it. Both are counted only on days with valid AQI.\n"
        "- **Models:** Poisson regressions with exposure offsets implemented in plain numpy (`src/poisson.py`), cluster-robust standard errors, city-level bootstraps. COVID displacement uses day-level bootstraps against the same window in 2019 and a month-by-month z-score against 2015-2019.\n")

    tg = R.get("tagging", {})
    prec = ""
    if tg.get("n_labelled"):
        bits = []
        a_ = tg.get("air_pollution_main_tag")
        if a_:
            bits.append(f"air-pollution main tag {pct(a_['precision'])} (95% CI {pct(a_['ci95'][0])} to {pct(a_['ci95'][1])})")
        for t_, lab_ in [("water_crisis", "water-crisis tag"), ("farmer_distress", "farmer-distress tag")]:
            if tg.get(t_):
                bits.append(f"{lab_} {pct(tg[t_]['precision'])} (95% CI {pct(tg[t_]['ci95'][0])} to {pct(tg[t_]['ci95'][1])})")
        rc_ = g(tg, "air_pollution_recall_within_pollution_word_pool", "recall")
        prec = (f" Precision from {tg['n_labelled']} hand-labelled headlines (annotator: {tg.get('annotator', 'not stated')}): " + "; ".join(bits) + "." +
                (f" Roughly {pct(rc_)} of the air-pollution headlines that contain pollution words are captured by the main tag (point estimate)." if rc_ else "") +
                " One annotator is not an independent check; re-labelling a subset by a second person is recommended.")
    add("## Limitations\n")
    add("- **The archive is a fixed-size daily sample with regime changes** (see above). Shares are relative, pre-2011 trends are not comparable, and how the daily sample was chosen is unknown.\n"
        "- **Keyword tagging** misses and mislabels headlines. A first audit found the original air-pollution rule too loose, so it was tightened (the original is a robustness check)." + (prec if prec else " There is no complete human-labelled precision/recall estimate yet (`python -m src.tag_audit make` creates a sample to label).") + "\n"
        "- **Headlines are not articles:** no information on prominence, depth or page placement; one English-language, urban-skewed outlet.\n"
        "- **AQI data:** monitor-based, unbalanced across cities (many start in 2018 or later), gappy, capped at 500, and an index rather than a health outcome. The Kaggle copy passed internal sanity checks but was not verified against CPCB." + (f" {', '.join(susp)} has an implausible series and is excluded." if susp else "") + "\n"
        "- **Small samples:** about 20 cities and few years per city. Cluster-robust intervals with few clusters are approximate. Many results are indicative, not conclusive.\n"
        "- **Severity data exist only for air pollution.** Water and farmer-distress coverage are described (trends, bursts) but not tested against real severity; adding IMD rainfall or NCRB farmer-suicide data would allow that.\n"
        "- **City desks are an editorial choice:** a city with no TOI supplement is 'neglected' partly by construction. Delhi's higher coverage may reflect legitimate newsworthiness (national audience, policy action, population exposed), so 'gap' describes a difference, not proof of bias.\n"
        "- **COVID window is four months** and confounded by real-world effects (cancelled sport and films, emptier roads and cleaner air).\n"
        "- Associations only; no causal claims.\n")

    add("## Reproduce\n")
    add("```bash\npip install -r requirements.txt\n# put india-news-headlines.csv and city_day.csv in data/raw/\npython run_all.py            # load, tag, aggregate, Q1-Q3, export app data\npython -m src.make_readme    # regenerate this README\nstreamlit run app.py         # interactive explorer\npython -m pytest -q\n```\n")
    add("## Data and licence\n")
    add("Headlines: Kulkarni, R. (2020), *Times of India News Headlines*, Harvard Dataverse, doi:10.7910/DVN/DPQMQH (CC0). AQI: Kaggle copy of CPCB city-day data (see the dataset page for its terms; the raw files are not redistributed here). Code: MIT.\n")
    return "\n".join(L)


def main(results_path=None, readme_path=None):
    text = build(results_path)
    out = Path(readme_path) if readme_path else ROOT / "README.md"
    out.write_text(text, encoding="utf-8")
    print(f"README written: {out} ({len(text)} characters)")


if __name__ == "__main__":
    main()
