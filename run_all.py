"""Run the whole pipeline.  python run_all.py            (full data)
                           python run_all.py --sample 0.03   (quick debug run on 3% of headlines; skips Q1)
"""
import argparse, time, logging
import pandas as pd
from src import load, tagging, aggregate, aggregate_city, q1_trends, q2_city, q3_covid, export_app_data
from src.config import ROOT


def out_dirs(sample):
    if sample is not None and sample < 1.0:
        return ROOT / "data" / "processed" / "sample", ROOT / "outputs" / "sample"
    return ROOT / "data" / "processed", ROOT / "outputs"


def step(name, fn):
    t = time.time()
    print(f"[{name}] start", flush=True)
    fn()
    print(f"[{name}] done {time.time() - t:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=None)
    ap.add_argument("--from-step", default="load", choices=["load", "tag", "aggregate", "city", "q1", "q2", "q3", "export"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pdir, odir = out_dirs(args.sample)
    sampled = args.sample is not None and args.sample < 1.0
    pdir.mkdir(parents=True, exist_ok=True)
    (odir / "figures").mkdir(parents=True, exist_ok=True)
    (odir / "tables").mkdir(parents=True, exist_ok=True)
    order = ["load", "tag", "aggregate", "city", "q1", "q2", "q3", "export"]
    go = lambda s: order.index(s) >= order.index(args.from_step)
    t0 = time.time()

    if go("load"):
        step("load", lambda: load.load_headlines(sample=args.sample))
    if go("tag"):
        def do_tag():
            d = pd.read_parquet(pdir / "headlines_clean.parquet")
            if "date" not in d.columns:
                d["date"] = pd.to_datetime(d["ym"])
            tagging.tag_topics(d).to_parquet(pdir / "headlines_tagged.parquet", index=False)
        step("tag", do_tag)
    if go("aggregate"):
        def do_agg():
            d = pd.read_parquet(pdir / "headlines_tagged.parquet")
            aggregate.aggregate(d, pdir)
        step("aggregate", do_agg)
    if go("city"):
        step("aggregate_city", lambda: aggregate_city.run(pdir))
    if go("q1") and not sampled:
        step("q1", q1_trends.main)
    if go("q2"):
        step("q2", lambda: q2_city.main(proc_dir=pdir, out_dir=odir))
    if go("q3"):
        step("q3", lambda: q3_covid.main(proc_dir=pdir, out_dir=odir))
    if go("export") and not sampled:
        step("export_app_data", lambda: export_app_data.run())
    print(f"TOTAL {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
