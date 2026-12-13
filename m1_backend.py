import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

SR = 16000
WIN = 4 * SR
MODELS = {"ours_stage3_codec": 0.6912, "ours_stage2_s2": 0.8068}
MODEL_NAME = os.environ.get("M1_MODEL", "ours_stage3_codec")
CALIB_SLOPE = MODELS.get(MODEL_NAME, 0.8068)
UNCERTAIN = 2.0
N_SEG = 14
MAX_SECONDS = 60


def risk_pct(score):
    return float(100.0 / (1.0 + np.exp(-CALIB_SLOPE * np.asarray(score, dtype=np.float64))))


def zone_pct():
    return int(round(risk_pct(-UNCERTAIN))), int(round(risk_pct(UNCERTAIN)))


def ckpt_path():
    cands = []
    if os.environ.get("M1_CKPT"):
        cands.append(Path(os.environ["M1_CKPT"]))
    cands += [ROOT / "models" / MODEL_NAME / "best.pt",
              ROOT.parent / "runs" / MODEL_NAME / "best.pt",
              Path(r"E:\Module 1\runs") / MODEL_NAME / "best.pt"]
    for p in cands:
        if p.exists():
            return p
    return None


@lru_cache(maxsize=1)
def get_detector():
    from fyp.infer import Detector
    p = ckpt_path()
    if p is None:
        raise FileNotFoundError("best.pt of %s not found (set the M1_CKPT environment variable)" % MODEL_NAME)
    return Detector(p, threshold=0.0, uncertain_margin=UNCERTAIN)


def status():
    try:
        det = get_detector()
        return True, "model %s on %s" % (MODEL_NAME, det.device)
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, e)


def decode_bytes(data, filename=""):
    from fyp.infer import to_mono16k
    suffix = Path(filename).suffix if filename else ""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".bin")
    try:
        tmp.write(data)
        tmp.close()
        x = to_mono16k(tmp.name)
    except Exception:
        return None
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    if x is None or len(x) < SR * 0.5:
        return None
    return x.astype(np.float32), SR, float(len(x) / SR)


def _envelope(x, n=80):
    win = 320
    nfr = max(len(x) // win, 2)
    fr = x[: nfr * win].reshape(nfr, win)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    sm = np.convolve(rms, np.ones(3) / 3, mode="same")
    env = np.interp(np.linspace(0, nfr - 1, n), np.arange(nfr), sm)
    return np.clip(np.sqrt(env / (np.percentile(env, 98) + 1e-9)), .08, 1.0).tolist()


def _heat(sal, rows=16, cols=32):
    g = np.asarray(sal, dtype=np.float64)
    g = g[: (g.shape[0] // rows) * rows].reshape(rows, -1, g.shape[1]).mean(axis=1)
    parts = np.array_split(np.arange(g.shape[1]), cols)
    g = np.stack([g[:, p].mean(axis=1) for p in parts], axis=1)
    g = g[::-1]
    return (g / (g.max() + 1e-9)).tolist()


def _segment_scores(det, x, whole_score):
    n = len(x)
    if n < WIN:
        return [float(whole_score)] * N_SEG
    starts = np.clip(((np.arange(N_SEG) + .5) / N_SEG * n - WIN / 2).astype(int), 0, n - WIN)
    wins = np.stack([x[s:s + WIN] for s in starts])
    return [float(v) for v in det._scores(wins)]


def analyze(y, sr):
    from fyp.infer import to_mono16k
    det = get_detector()
    x_full = to_mono16k(y, sr)
    dur = len(x_full) / SR
    x = x_full[: MAX_SECONDS * SR]
    r = det.predict(x, sr=SR, explain=True)
    seg = _segment_scores(det, x, r["score"])
    k = int(r.get("explained_window", 0))
    note = r.get("note", "")
    if dur > MAX_SECONDS:
        note += " Only the first %d s were analyzed." % MAX_SECONDS
    return dict(
        verdict=r["verdict"], score=float(r["score"]), risk_pct=risk_pct(r["score"]), warnings=list(r["warnings"]),
        note=note, rms_db=float(r["rms_db"]), windows=r["windows"], dur=float(dur),
        segments=[float(risk_pct(s) / 100.0) for s in seg],
        env=_envelope(x), heat=_heat(r["saliency"]), win_start=float(k * 4.0), model=r.get("model", MODEL_NAME),
        zone=list(zone_pct()),
    )
