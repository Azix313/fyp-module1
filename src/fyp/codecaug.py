"""Step 33: REAL codec augmentation (Opus / MP3 / AAC) with PyAV.
Why: Step 33 test showed that Opus (the WhatsApp voice-note codec) moves the model score towards 'fake'
by +3.7 to +5, and the old mu-law augmentation never contained a real Opus codec.
Used at training time (random codec on part of each batch) and by the codec evaluation script."""
import os
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np

SR = 16000
# (name, ffmpeg codec, container, bit rates, internal sample rate, file extension, chunk size)
CODECS = {
    "opus": ("libopus", "ogg", [8000, 12000, 16000, 24000, 32000], 48000, ".ogg", 960),
    "mp3": ("libmp3lame", "mp3", [32000, 48000, 64000, 128000], 44100, ".mp3", 1152),
    "aac": ("aac", "ipod", [32000, 48000, 96000], 44100, ".m4a", 1024),
}
WEIGHTS = {"opus": 0.5, "mp3": 0.25, "aac": 0.25}   # Opus is the codec we must fix, so it gets half


def _resample(x, a, b):
    from scipy.signal import resample_poly
    g = gcd(int(a), int(b))
    return resample_poly(x, int(b) // g, int(a) // g).astype("float32")


def _encode(path, x16, codec, fmt, bit_rate, rate, fs):
    import av
    x = x16 if rate == SR else _resample(x16, SR, rate)
    cont = av.open(str(path), mode="w", format=fmt)
    st = cont.add_stream(codec, rate=rate)
    st.bit_rate = bit_rate
    try:
        st.layout = "mono"
    except Exception:
        pass
    pts = 0
    for i in range(0, len(x), fs):
        ch = x[i:i + fs]
        if len(ch) < fs:
            ch = np.pad(ch, (0, fs - len(ch)))
        fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(ch[None].astype("float32")), format="fltp", layout="mono")
        fr.sample_rate = rate
        fr.pts = pts
        pts += fs
        for p in st.encode(fr):
            cont.mux(p)
    for p in st.encode(None):
        cont.mux(p)
    cont.close()


def roundtrip(x16, kind, bit_rate, tmpdir):
    """float32 mono 16 kHz clip -> encode with `kind` at `bit_rate` -> decode -> clip of the SAME length."""
    from fyp.infer import to_mono16k   # same decoder the website uses
    codec, fmt, _, rate, ext, fs = CODECS[kind]
    p = Path(tmpdir) / (f"c{os.getpid()}_{random.getrandbits(48):x}{ext}")
    try:
        _encode(p, x16.astype("float32"), codec, fmt, bit_rate, rate, fs)
        y = np.asarray(to_mono16k(str(p)), dtype="float32")
    finally:
        try:
            p.unlink()
        except OSError:
            pass
    T = len(x16)
    if len(y) >= T:
        y = y[:T]
    else:
        y = np.pad(y, (0, T - len(y)))
    return np.clip(y, -1, 1)


def pick(rng=random):
    kind = rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
    return kind, rng.choice(CODECS[kind][2])


def self_test():
    """Run once before training: every codec must work, else stop with a clear message."""
    x = (np.random.randn(SR * 2) * 0.05).astype("float32")
    with tempfile.TemporaryDirectory() as d:
        for k, spec in CODECS.items():
            y = roundtrip(x, k, spec[2][0], d)
            assert len(y) == len(x) and np.isfinite(y).all(), k


class CodecAug:
    """Batch-wise real codec augmentation. __call__(x) takes a torch tensor (B, T) in [-1, 1] on any device,
    returns the same shape; a random fraction p of the clips goes through a random codec/bit-rate."""

    def __init__(self, p=0.4, workers=4, seed=None):
        self.p = p
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.tmp = tempfile.mkdtemp(prefix="codecaug_")
        self.rng = random.Random(seed)
        self.n_ok = 0
        self.n_fail = 0

    def _one(self, x, kind, br):
        try:
            return roundtrip(x, kind, br, self.tmp), True
        except Exception:
            return x, False

    def np_batch(self, x, p=None, kinds=None):
        """x: (B, T) float32 numpy. Returns (new_x, n_changed). kinds: list of (kind, bitrate) to force."""
        p = self.p if p is None else p
        out = x.copy()
        jobs = []
        for i in range(len(x)):
            if kinds is not None:
                jobs.append((i, *kinds[i % len(kinds)]))
            elif self.rng.random() < p:
                jobs.append((i, *pick(self.rng)))
        futs = [(i, self.pool.submit(self._one, x[i], k, b)) for i, k, b in jobs]
        for i, f in futs:
            y, ok = f.result()
            out[i] = y
            self.n_ok += ok
            self.n_fail += (not ok)
        return out, len(jobs)

    def __call__(self, x):
        import torch
        arr = x.detach().float().cpu().numpy()
        out, _ = self.np_batch(arr)
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)
