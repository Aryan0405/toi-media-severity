"""Precision audit for the topic tags.

  python -m src.tag_audit make     writes outputs/tables/precision_audit.csv (a stratified random sample to label by hand)
  python -m src.tag_audit import-labels FILE   merges labels (columns id,label[,check]) into precision_audit.csv; a non-empty
                                   `check` is a substring that must appear in that row's headline (guards against misaligned files)
  python -m src.tag_audit score [--annotator "who labelled"]   reads the labels (1 = on-topic, 0 = not, blank = not yet labelled) and writes
                                   precision with 95% Wilson intervals into results.json["tagging"]

Strata for air pollution: 'explicit' (explicit air terms), 'context' (bare 'pollution' + an air-context word),
'broad_only' (bare 'pollution' without air context; excluded from the main tag). The overall precision of the MAIN
tag is the stratum-size-weighted mean of 'explicit' and 'context'.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ROOT, DATA_PROCESSED
from .utils import update_results, wilson


def make_samples(proc_dir=None, out_dir=None, n_air=50, n_other=100, seed=42, force=False):
    proc = Path(proc_dir) if proc_dir else DATA_PROCESSED
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    path = out / "tables" / "precision_audit.csv"
    if path.exists() and not force:
        print(f"{path} exists (keeping any labels); use force=True / --force to overwrite")
        return path
    cols = ["date", "headline_category", "text_lc", "air_pollution", "air_pollution_strict", "pollution_broad", "water_crisis", "farmer_distress"]
    df = pd.read_parquet(proc / "headlines_tagged.parquet", columns=cols)
    rng = np.random.default_rng(seed)
    strata = {
        ("air_pollution", "explicit"): (df["air_pollution_strict"].astype(bool), n_air),
        ("air_pollution", "context"): (df["air_pollution"].astype(bool) & ~df["air_pollution_strict"].astype(bool), n_air),
        ("air_pollution", "broad_only"): (df["pollution_broad"].astype(bool) & ~df["air_pollution"].astype(bool), n_air),
        ("water_crisis", "all"): (df["water_crisis"].astype(bool), n_other),
        ("farmer_distress", "all"): (df["farmer_distress"].astype(bool), n_other),
    }
    parts = []
    for (topic, stratum), (mask, n) in strata.items():
        sub = df[mask.to_numpy()]
        if not len(sub):
            continue
        pick = sub.iloc[rng.choice(len(sub), size=min(n, len(sub)), replace=False)]
        parts.append(pd.DataFrame({"topic": topic, "stratum": stratum, "stratum_size": len(sub), "date": pd.to_datetime(pick["date"]).dt.date,
                                   "category": pick["headline_category"].astype(str), "headline": pick["text_lc"].astype(str), "label": ""}))
    res = pd.concat(parts, ignore_index=True)
    res.insert(0, "id", range(1, len(res) + 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, index=False)
    print(f"wrote {len(res)} headlines to {path}. Fill the 'label' column (1 on-topic / 0 not) and run: python -m src.tag_audit score")
    return path


def import_labels(labels_path, out_dir=None):
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    path = out / "tables" / "precision_audit.csv"
    d = pd.read_csv(path)
    L = pd.read_csv(labels_path)
    if not {"id", "label"} <= set(L.columns):
        raise ValueError("labels file needs columns id,label")
    if "check" in L.columns:
        for _, r in L[L["check"].notna() & (L["check"].astype(str) != "")].iterrows():
            hit = d.loc[d["id"] == r["id"], "headline"]
            if hit.empty or str(r["check"]).lower() not in str(hit.iloc[0]).lower():
                raise ValueError(f"row id {r['id']}: expected '{r['check']}' in the headline but found {hit.iloc[0] if len(hit) else 'nothing'!r}. "
                                 "The labels file does not match this sample (was precision_audit.csv regenerated?).")
    d["label"] = d["id"].map(L.drop_duplicates("id").set_index("id")["label"])
    d.to_csv(path, index=False)
    print(f"imported {int(d['label'].notna().sum())} labels into {path}")
    return d


def score(out_dir=None, annotator=None):
    out = Path(out_dir) if out_dir else ROOT / "outputs"
    d = pd.read_csv(out / "tables" / "precision_audit.csv")
    d["label"] = pd.to_numeric(d["label"], errors="coerce")
    d = d.dropna(subset=["label"])
    if d.empty:
        print("no labels found")
        return {}
    res = {"n_labelled": int(len(d)), "strata": {}, "annotator": annotator or "not stated"}
    for (topic, stratum), g in d.groupby(["topic", "stratum"]):
        k, n = int(g["label"].sum()), int(len(g))
        c, lo, hi = wilson(k, n)
        res["strata"][f"{topic}/{stratum}"] = {"labelled": n, "on_topic": k, "precision": k / n, "ci95": [lo, hi], "stratum_size": int(g["stratum_size"].iloc[0])}
    # stratified precision of the main air tag
    parts = [(res["strata"].get(f"air_pollution/{s}")) for s in ("explicit", "context")]
    if all(parts):
        N = sum(p["stratum_size"] for p in parts)
        w = [p["stratum_size"] / N for p in parts]
        pr = sum(wi * p["precision"] for wi, p in zip(w, parts))
        var = sum(wi ** 2 * p["precision"] * (1 - p["precision"]) / p["labelled"] for wi, p in zip(w, parts))
        res["air_pollution_main_tag"] = {"precision": pr, "ci95": [max(0, pr - 1.96 * var ** 0.5), min(1, pr + 1.96 * var ** 0.5)],
                                         "method": "stratified (explicit + context strata weighted by size), normal approximation"}
    bo = res["strata"].get("air_pollution/broad_only")
    if bo and all(parts):
        tp_main = sum(p["stratum_size"] * p["precision"] for p in parts)
        missed = bo["stratum_size"] * bo["precision"]
        res["air_pollution_recall_within_pollution_word_pool"] = {
            "estimated_true_air_headlines_in_main_tag": tp_main, "estimated_true_air_headlines_excluded_from_main_tag": missed,
            "recall": tp_main / (tp_main + missed) if tp_main + missed > 0 else None,
            "note": "point estimate only; covers headlines that contain pollution words, not headlines with no such cue at all"}
    for t in ("water_crisis", "farmer_distress"):
        s = res["strata"].get(f"{t}/all")
        if s:
            res[t] = {"precision": s["precision"], "ci95": s["ci95"], "n_labelled": s["labelled"]}
    update_results("tagging", res, out)
    print({k: v for k, v in res.items() if k != "strata"})
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "make"
    if cmd == "make":
        make_samples(force="--force" in sys.argv)
    elif cmd == "import-labels":
        import_labels(sys.argv[2])
    elif cmd == "score":
        ann = sys.argv[sys.argv.index("--annotator") + 1] if "--annotator" in sys.argv else None
        score(annotator=ann)
    else:
        print(__doc__)
