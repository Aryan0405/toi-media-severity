"""End-to-end test of aggregate_city -> Q2 -> Q3 on synthetic data with a KNOWN planted effect:
coverage proportional to AQI (elasticity 1) in every city, Delhi has ~3.3x the base rate,
pollution coverage halves after 11 Mar 2020, cricket nearly stops after the lockdown."""
import json
from pathlib import Path
from synth import make_project
from src import aggregate, aggregate_city, q2_city, q3_covid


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
    r2 = q2_city.main(proc_dir=proc, out_dir=out, aqi_path=aqi, n_boot=30)
    r3 = q3_covid.main(proc_dir=proc, out_dir=out, aqi_path=aqi)

    res = _strict_json(out / "results.json")
    assert "Delhi" in res["q2"]["mapping"]["cities_with_supplement"]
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
