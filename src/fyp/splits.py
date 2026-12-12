"""Speaker-disjoint splits. NEVER let a speaker appear in two splits."""
import numpy as np
import pandas as pd

def speaker_disjoint_split(df, speaker_col="speaker", fracs=(0.6, 0.2, 0.2), seed=42):
    """Adds a 'split' column (train/dev/test). Whole speakers go to one split only."""
    assert abs(sum(fracs) - 1) < 1e-6
    spk = np.array(sorted(df[speaker_col].astype(str).unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(spk)
    n = len(spk)
    n_tr = max(1, int(round(fracs[0] * n)))
    n_dv = max(1, int(round(fracs[1] * n)))
    if n_tr + n_dv >= n:
        n_dv = max(1, n - n_tr - 1)
    where = {}
    for i, s in enumerate(spk):
        where[s] = "train" if i < n_tr else ("dev" if i < n_tr + n_dv else "test")
    out = df.copy()
    out["split"] = out[speaker_col].astype(str).map(where)
    return out

def leave_group_out_folds(df, group_col, n_folds=None, seed=42):
    """Adds 'fold' column. n_folds=None -> one fold per group (leave-one-group-out).
    IEMOCAP: group=session (5 folds). UrduSER/CREMA-D: group=actor."""
    groups = np.array(sorted(df[group_col].astype(str).unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    k = len(groups) if n_folds is None else n_folds
    gf = {g: i % k for i, g in enumerate(groups)}
    out = df.copy()
    out["fold"] = out[group_col].astype(str).map(gf)
    return out

def assert_disjoint(df, speaker_col="speaker", split_col="split"):
    sets = {s: set(g[speaker_col].astype(str)) for s, g in df.groupby(split_col)}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = sets[names[i]] & sets[names[j]]
            assert not inter, f"Speaker leak between {names[i]} and {names[j]}: {sorted(inter)[:5]}"
    return True
