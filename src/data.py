"""Turkey data contract; old CarDekho split is never reused."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.preprocessing import RAW_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
# Scope fixed before splitting, not estimated from test prices.
MIN_YEAR, MAX_YEAR = 1980, 2025
MAX_KM, MAX_PRICE = 1_000_000, 100_000_000


def read_raw():
    meta = json.loads((ROOT / "data/source.json").read_text(encoding="utf-8"))
    path = ROOT / "data/raw" / meta["filename"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Source checksum mismatch.")
    return pd.read_csv(path)


def eligible_rows(frame):
    required = frame[["marka", "seri", "yil", "kilometre", "fiyat"]].notna().all(axis=1)
    valid = required & frame.yil.between(MIN_YEAR, MAX_YEAR) & frame.yil.mod(1).eq(0)
    valid &= frame.kilometre.between(0, MAX_KM) & frame.fiyat.between(1, MAX_PRICE)
    valid &= np.isfinite(frame.fiyat) & np.isfinite(frame.kilometre)
    return frame.loc[valid].drop_duplicates(subset=RAW_COLUMNS + ["fiyat"])


def group_keys(frame):
    return pd.MultiIndex.from_frame(frame[RAW_COLUMNS].astype(object).fillna("<MISSING>").astype(str))


def load_split():
    frame = read_raw()
    manifest = json.loads((ROOT / "reports/split_manifest.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != json.loads((ROOT / "data/source.json").read_text())["sha256"]:
        raise ValueError("Wrong split for dataset.")
    tr, te = manifest["train_indices"], manifest["test_indices"]
    if set(tr) & set(te) or set(tr) | set(te) != set(eligible_rows(frame).index):
        raise ValueError("Invalid fixed split.")
    groups = pd.factorize(group_keys(frame))[0]
    if set(groups[tr]) & set(groups[te]):
        raise ValueError("Input group leakage.")
    return frame.loc[tr, RAW_COLUMNS], frame.loc[te, RAW_COLUMNS], frame.loc[tr, "fiyat"], frame.loc[te, "fiyat"], groups[tr]
