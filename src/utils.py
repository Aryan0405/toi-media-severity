import json, hashlib, logging
from pathlib import Path
import numpy as np
from .config import ROOT, OUTPUTS

def require_columns(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

def assert_no_nulls(df, cols, name):
    for c in cols:
        if df[c].isna().any():
            n = int(df[c].isna().sum())
            raise ValueError(f"{name}: nulls in {c}: {n}")

def update_results(key, d):
    p = OUTPUTS / "results.json"
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except Exception:
            data = {}
    data[key] = d
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, default=str))

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return (float(center), float(center-half), float(center+half))

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
