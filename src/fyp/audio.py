"""Shared audio I/O + features. Every module uses these, so all models see identical preprocessing."""
import numpy as np
from math import gcd
from scipy.signal import resample_poly

SR = 16000

def load_audio(path, sr=SR):
    """Load any audio file -> mono float32 at `sr`."""
    import soundfile as sf
    x, orig = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if orig != sr:
        g = gcd(int(orig), int(sr))
        x = resample_poly(x, sr // g, orig // g).astype("float32")
    return x

def fix_length(x, n, random_crop=False, rng=None):
    """Crop or repeat-pad to exactly n samples."""
    if len(x) >= n:
        if random_crop:
            rng = rng or np.random
            s = rng.randint(0, len(x) - n + 1)
        else:
            s = 0
        return x[s:s + n]
    reps = int(np.ceil(n / max(len(x), 1)))
    return np.tile(x, reps)[:n]

def peak_normalize(x, eps=1e-8):
    return x / (np.abs(x).max() + eps)

def log_mel(x, sr=SR, n_fft=512, hop=160, n_mels=80):
    """Log-mel spectrogram (n_mels, frames) as numpy. Requires torch+torchaudio."""
    import torch, torchaudio
    mel = torchaudio.transforms.MelSpectrogram(sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    m = mel(torch.from_numpy(x).unsqueeze(0))
    return torch.log(m + 1e-6).squeeze(0).numpy()


def trim_silence(x, sr=SR, thr_db=-40.0, margin=0.05):
    """Cut leading/trailing silence. A 10 ms block counts as silent if it is `thr_db` dB below the
    loudest block. `margin` seconds are kept on both sides. (Proposal: 'silence trimming'.)"""
    blk = max(sr // 100, 1)
    n = len(x) // blk
    if n < 3:
        return x
    e = np.sqrt((x[: n * blk].reshape(n, blk) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(e / (e.max() + 1e-12) + 1e-12)
    idx = np.flatnonzero(db > thr_db)
    if len(idx) == 0:
        return x
    m = int(margin * sr)
    return x[max(idx[0] * blk - m, 0): min((idx[-1] + 1) * blk + m, len(x))]


def rms_normalize(x, target_db=-26.0):
    """Scale the clip to a fixed RMS level. (Proposal: 'loudness normalization'.)"""
    r = float(np.sqrt((x ** 2).mean()))
    if r < 1e-6:
        return x
    return np.clip(x * (10 ** (target_db / 20) / r), -1.0, 1.0).astype("float32")
