import argparse, time, logging
from pathlib import Path
import pandas as pd
from src import load, tagging, aggregate
from src.config import ROOT

def out_dirs(sample):
    if sample is not None and sample < 1.0:
        return ROOT / "data" / "processed" / "sample", ROOT / "outputs" / "sample"
    return ROOT / "data" / "processed", ROOT / "outputs"

def step(name, fn):
    t = time.time()
    print(f"[{name}] start")
    fn()
    print(f"[{name}] done {time.time()-t:.1f}s")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd_dir, out_dir = out_dirs(args.sample)
    pd_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step("load", lambda: load.load_headlines(sample=args.sample))
    def do_tag():
        d = pd.read_parquet(pd_dir / "headlines_clean.parquet")
        if "date" not in d.columns:
            d["date"] = pd.to_datetime(d["ym"])
        d = tagging.tag_topics(d)
        d.to_parquet(pd_dir / "headlines_tagged.parquet", index=False)
    step("tag", do_tag)
    def do_agg():
        d = pd.read_parquet(pd_dir / "headlines_tagged.parquet")
        if "text_lc" not in d.columns:
            d["text_lc"] = ""
        aggregate.aggregate(d, pd_dir)
    step("aggregate", do_agg)
    print(f"TOTAL {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
