"""Stage 2 helpers (no torch): speaker-disjoint split of the LUMS Urdu cache."""
from pathlib import Path

import numpy as np
import pandas as pd


def lums_split(cache_dir, fracs=(0.6, 0.2, 0.2), seed=42):
    """Row indices of lums_meta.csv for train / dev / test. Whole speakers go to ONE part only."""
    meta = pd.read_csv(Path(cache_dir) / "lums_meta.csv")
    spk = meta["speaker"].astype(str)
    uniq = np.array(sorted(spk.unique()))
    if len(uniq) < 5:
        raise RuntimeError(f"LUMS has only {len(uniq)} speaker ids ({list(uniq)[:5]}); the speaker parsing needs a fix.")
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    a = int(round(fracs[0] * n))
    b = a + int(round(fracs[1] * n))
    part = {s: "train" for s in uniq[:a]}
    part.update({s: "dev" for s in uniq[a:b]})
    part.update({s: "test" for s in uniq[b:]})
    sp = spk.map(part).to_numpy()
    out = {k: np.flatnonzero(sp == k) for k in ("train", "dev", "test")}
    for k, ix in out.items():
        if len(np.unique(meta["y"].to_numpy()[ix])) < 2:
            raise RuntimeError(f"LUMS {k} part has one class only; change --seed in lums_split.")
    for x, y in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not set(spk.iloc[out[x]]) & set(spk.iloc[out[y]]), "speaker leak"
    return out
