"""End-to-end test of aggregate_city -> Q2 -> Q3 on synthetic data with a KNOWN planted effect:
coverage proportional to AQI (elasticity 1) in every city, Delhi has ~3.3x the base rate,
pollution coverage halves after 11 Mar 2020, cricket nearly stops after the lockdown."""
import json
from pathlib import Path
from synth import make_project
import runpy, shutil, sys
from unittest.mock import MagicMock
from src import aggregate, aggregate_city, q1_trends, q2_city, q3_covid, export_app_data, make_readme, tag_audit


def _strict_json(p):
    def bad(x):
        raise ValueError(f"non-finite constant in JSON: {x}")
    return json.loads(Path(p).read_text(), parse_constant=bad)


def test_pipeline(tmp_path):
    df = make_project(tmp_path)
    proc, out = tmp_path / "data" / "processed", tmp_path / "outputs"
    aqi = tmp_path / "data" / "raw" / "city_day.csv"
    aggregate.aggregate(df, proc)
    aggregate_city.run(proc)
    r1 = q1_trends.main(proc_dir=proc, out_dir=out)
    r2 = q2_city.main(proc_dir=proc, out_dir=out, aqi_path=aqi, n_boot=30)
    r3 = q3_covid.main(proc_dir=proc, out_dir=out, aqi_path=aqi)

    res = _strict_json(out / "results.json")
    assert "Delhi" in res["q2"]["mapping"]["cities_with_supplement"]
    q1 = res["q1"]
    assert q1["regimes"]["stable_window"][0] <= 2016 and q1["regimes"]["stable_window"][1] == 2019
    assert q1["trend_stable_window"]["air_pollution"]["irr_per_year"] > 0
    assert q1["composition_adjusted"]["by_topic"]["air_pollution"]["adjusted_first_last"]
    assert q1["cap_break_2019"]["rows"]
    for name in ["fig_q1_volume_regimes", "fig_q1_trends_monthly", "fig_q1_issues_vs_entertainment", "fig_q1_cap_break"]:
        assert (out / "figures" / f"{name}.png").stat().st_size > 5000
    assert res["q2"]["aqi_quality"]["suspect_cities"] == ["Ahmedabad"]
    flags = {f["aqi_city"]: f["flag"] for f in res["q2"]["neglect_flags"]}
    assert flags["Ahmedabad"].startswith("excluded")
    assert "Ahmedabad" not in res["q2"]["delhi_vs_peers_A"]["peers"]
    assert "leave_one_city_out" in res["q2"]["delhi_excess_A"]
    ex = res["q2"]["delhi_excess_A"]
    assert 2.0 < ex["ratio_actual_over_predicted"] < 5.0           # planted ~3.3
    assert 0.6 < ex["aqi_elasticity"] < 1.4                        # planted 1.0
    assert 0.6 < res["q2"]["daily_panel"]["elasticity_pooled"]["beta"] < 1.6
    wb = res["q2"]["within_band_delhi_vs_others"]
    assert any(2.0 < w["ratio"] < 5.0 for w in wb)

    disp = {(d["baseline"], d["topic"]): d for d in res["q3"]["displacement"]}
    assert disp[("2019", "cricket")]["verdict"].startswith("displaced")
    assert "share_ratio" in disp[("2017_2019", "cricket")]
    assert res["q3"]["volume_stability"]["by_year"]
    assert "negligible" in disp[("2019", "n_total")]["verdict"] or "no detectable" in disp[("2019", "n_total")]["verdict"]
    assert disp[("2019", "n_total")]["ratio_per_day"] > 0.9
    ev = res["q3"]["pollution_expected_vs_actual"]["results"]
    assert ev["Delhi"]["ratio_actual_over_expected"] < 0.9         # planted ~0.5

    for name in ["fig_q2_scatter_city", "fig_q2_city_irr_forest", "fig_q2_band_response", "fig_q3_displacement_bars",
                 "fig_q3_pollution_expected_vs_actual", "fig_q3_zscores"]:
        assert (out / "figures" / f"{name}.png").stat().st_size > 5000


def _fake_streamlit():
    """Stand-in for streamlit so app.py can be executed (all tabs) without a server; any st.error fails the test."""
    st = MagicMock()
    st.cache_data = lambda fn: fn
    st.columns.side_effect = lambda n: [st] * (n if isinstance(n, int) else len(n))
    st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
    st.multiselect.side_effect = lambda label, options, default=None, **k: default if default is not None else list(options)
    st.radio.side_effect = lambda label, options, **k: list(options)[0]
    st.slider.side_effect = lambda label, a, b, v=None, **k: v if v is not None else a
    st.selectbox.side_effect = lambda label, options, **k: list(options)[0]
    st.text_input.return_value = ""
    st.button.return_value = False

    class SS(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
    st.session_state = SS()

    def _err(msg, *a, **k):
        raise AssertionError(f"st.error: {msg}")
    st.error.side_effect = _err
    st.stop.side_effect = SystemExit
    return st


def test_export_readme_and_app(tmp_path, monkeypatch):
    df = make_project(tmp_path)
    proc, out = tmp_path / "data" / "processed", tmp_path / "outputs"
    aqi = tmp_path / "data" / "raw" / "city_day.csv"
    aggregate.aggregate(df, proc)
    aggregate_city.run(proc)
    q1_trends.main(proc_dir=proc, out_dir=out)
    q2_city.main(proc_dir=proc, out_dir=out, aqi_path=aqi, n_boot=20)
    q3_covid.main(proc_dir=proc, out_dir=out, aqi_path=aqi)
    app_dir = tmp_path / "app_data"
    export_app_data.run(proc_dir=proc, out_dir=out, app_dir=app_dir, per_topic_year=20)
    for name in ["results.json", "agg_monthly.parquet", "q2_neglected_cities.csv", "headline_sample.parquet"]:
        assert (app_dir / name).exists(), name

    tag_audit.make_samples(proc_dir=proc, out_dir=out, n_air=5, n_other=5)
    import pandas as pd
    pa = pd.read_csv(out / "tables" / "precision_audit.csv")
    pa["label"] = 1
    pa.to_csv(out / "tables" / "precision_audit.csv", index=False)
    tag_audit.score(out_dir=out, annotator="unit-test annotator")
    make_readme.main(results_path=out / "results.json", readme_path=tmp_path / "README.md")
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "TL;DR" in text and "Limitations" in text
    assert "unit-test annotator" in text            # annotator disclosure reaches the README
    assert "**Trends.**" in text
    for bad in ["None", "nan", "inf%"]:
        assert bad not in text, f"README contains {bad!r}"

    shutil.copy(Path(__file__).resolve().parent.parent / "app.py", tmp_path / "app.py")
    monkeypatch.setitem(sys.modules, "streamlit", _fake_streamlit())
    runpy.run_path(str(tmp_path / "app.py"), run_name="__main__")


def test_tag_audit_and_sensitivity(tmp_path):
    import pandas as pd
    df = make_project(tmp_path)
    proc, out = tmp_path / "data" / "processed", tmp_path / "outputs"
    aqi = tmp_path / "data" / "raw" / "city_day.csv"
    aggregate.aggregate(df, proc)
    aggregate_city.run(proc)
    path = tag_audit.make_samples(proc_dir=proc, out_dir=out, n_air=10, n_other=10)
    d = pd.read_csv(path)
    assert {"topic", "stratum", "headline", "label"} <= set(d.columns) and len(d) > 10
    d["label"] = 1
    d.to_csv(path, index=False)
    r = tag_audit.score(out_dir=out)
    assert r["n_labelled"] == len(d)
    q2 = q2_city.main(proc_dir=proc, out_dir=out, aqi_path=aqi, n_boot=20)
    assert "air_pollution_strict" in q2["tag_sensitivity"] and "pollution_broad" in q2["tag_sensitivity"]
    q1 = q1_trends.main(proc_dir=proc, out_dir=out)
    assert "pollution_broad" in q1["trend_robustness_tag_variants"]


def test_import_labels_checks_alignment(tmp_path):
    import pandas as pd
    import pytest
    df = make_project(tmp_path)
    proc, out = tmp_path / "data" / "processed", tmp_path / "outputs"
    aggregate.aggregate(df, proc)
    path = tag_audit.make_samples(proc_dir=proc, out_dir=out, n_air=5, n_other=5)
    d = pd.read_csv(path)
    good = pd.DataFrame({"id": d["id"], "label": 1, "check": ""})
    good.loc[0, "check"] = str(d.loc[0, "headline"])[:12]
    lp = tmp_path / "labels.csv"
    good.to_csv(lp, index=False)
    tag_audit.import_labels(lp, out_dir=out)
    r = tag_audit.score(out_dir=out, annotator="unit test")
    assert r["annotator"] == "unit test" and r["n_labelled"] == len(d)
    bad = good.copy()
    bad.loc[0, "check"] = "this text is not in the headline"
    bad.to_csv(lp, index=False)
    with pytest.raises(ValueError):
        tag_audit.import_labels(lp, out_dir=out)
