"""Inference + explanation for the backend / Streamlit UI (Module 1).

    from fyp.infer import Detector
    det = Detector("E:/Module 1/runs/ours_stage2/best.pt")
    r = det.predict("clip.wav", explain=True)          # path, or (numpy_array, sample_rate)
    r["label"], r["score"], r["windows"]               # 'spoof' / 'bonafide', raw score, one score per 4 s window
    fig = explanation_figure(r)                        # matplotlib figure (log-mel + saliency)

Score = logit(fake) - logit(real). score > threshold  ->  'spoof'. Default threshold 0 (the model's own decision).
Three-way verdict (decided in Step 31): scores within +-2 of the threshold are "uncertain" (r["verdict"] = real / uncertain / fake).
Input checks (Step 30): audio under 1 s -> verdict "too_short", almost silent audio -> "no_speech"; r["warnings"] lists clipping / short audio.
On the test sets this gives 99.4 % accuracy on LA eval and 97.6 % on LUMS Urdu, but 1.6 % and 14.1 % of the clips are left uncertain;
on real-world audio (In-The-Wild) the model is over-suspicious, so show r["note"] next to the score.
Long clips are cut into consecutive 4 s windows (the length the model was trained on, up to max_windows); the clip score
is the MEAN of the window scores. Short clips are repeated to 4 s, exactly as in training.
The saliency map is the gradient of the score with respect to the log-mel input, smoothed: it shows where the
model's decision is most sensitive. It explains the MODEL; it is not proof of where an artefact is.
"""
from pathlib import Path

import numpy as np

SR = 16000
WIN = 4 * SR
MIN_SECONDS = 1.0     # shorter audio is not judged (verdict "too_short")
SILENCE_DB = -60.0    # quieter than this (RMS, dB re full scale) is not judged (verdict "no_speech")


def split_windows(x, max_windows=15):
    """mono 16 kHz float array -> (n, 64000) windows. <4 s: repeat-padded. Last partial window (>=1 s) is repeat-padded too."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0:
        raise ValueError("empty audio")
    if len(x) < WIN:
        return np.tile(x, int(np.ceil(WIN / len(x))))[:WIN][None]
    n_full = len(x) // WIN
    wins = [x[i * WIN:(i + 1) * WIN] for i in range(n_full)]
    rest = x[n_full * WIN:]
    if len(rest) >= SR:
        wins.append(np.tile(rest, int(np.ceil(WIN / len(rest))))[:WIN])
    return np.stack(wins[:max_windows])


def _read_any(path):
    """Same decoding as the cache script: soundfile first, PyAV (ffmpeg) as fallback. -> mono float32 at 16 kHz."""
    from fyp.audio import load_audio
    try:
        return load_audio(path, SR)
    except Exception:
        import av
        from math import gcd
        from scipy.signal import resample_poly
        c = av.open(str(path))
        st = c.streams.audio[0]
        parts = []
        for fr in c.decode(st):
            a = fr.to_ndarray()
            a = a.astype(np.float32) / np.iinfo(a.dtype).max if a.dtype.kind == "i" else a.astype(np.float32)
            ch = len(fr.layout.channels)
            parts.append(a.reshape(ch, -1).mean(0) if a.shape[0] == ch else a.mean(0))
        orig = st.rate
        c.close()
        x = np.concatenate(parts)
        if orig != SR:
            g = gcd(int(orig), SR)
            x = resample_poly(x, SR // g, int(orig) // g).astype("float32")
        return x


def to_mono16k(audio, sr=None):
    if isinstance(audio, (str, Path)):
        return _read_any(audio)
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1 if x.shape[0] > x.shape[1] else 0)
    if sr is None:
        raise ValueError("pass sr when giving an array")
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype("float32")
    return x


class Detector:
    def __init__(self, ckpt, device=None, threshold=0.0, uncertain_margin=2.0):
        import torch
        from fyp.m1 import LogMel, build_model
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt, map_location=self.device)
        self.model_name = ck.get("args", {}).get("model", "lcnn")
        self.model = build_model(self.model_name).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.front = LogMel().to(self.device)
        self.threshold = float(threshold)
        self.uncertain_margin = float(uncertain_margin)
        self.epoch = ck.get("epoch")

    def _scores(self, wins, bs=32):
        from fyp.m1 import spoof_score
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(wins), bs):
                x = torch.from_numpy(wins[i:i + bs]).to(self.device)
                out.append(spoof_score(self.model(self.front(x))).cpu().numpy())
        return np.concatenate(out)

    def _saliency(self, win):
        """-> (log-mel (80, T), saliency (80, T) in 0..1) for ONE 4 s window."""
        from fyp.m1 import spoof_score
        from scipy.ndimage import gaussian_filter
        torch = self.torch
        x = torch.from_numpy(win[None]).to(self.device)
        with torch.no_grad():
            mel = self.front(x)
        mel = mel.clone().requires_grad_(True)
        # cuDNN refuses GRU backward in eval mode, so switch cuDNN off for this one call
        with torch.backends.cudnn.flags(enabled=False):
            score = spoof_score(self.model(mel))[0]
            score.backward()
        g = mel.grad[0, 0].abs().cpu().numpy()
        g = gaussian_filter(g, sigma=(1.5, 3.0))
        g = g / (np.percentile(g, 99) + 1e-12)
        return mel[0, 0].detach().cpu().numpy(), np.clip(g, 0, 1)

    def predict(self, audio, sr=None, explain=False, max_windows=15):
        x = to_mono16k(audio, sr)
        wins = split_windows(x, max_windows)
        s = self._scores(wins)
        score = float(np.mean(s))
        # input checks (Step 30: a 0.3 s clip of REAL speech scored +3.96 = "fake", silence scored +1.37)
        dur = len(x) / SR
        rms_db = float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9))
        clipped = float(np.mean(np.abs(x) >= 0.99))
        warnings = []
        verdict = ("uncertain" if abs(score - self.threshold) <= self.uncertain_margin
                   else ("fake" if score > self.threshold else "real"))
        if dur < MIN_SECONDS:
            verdict = "too_short"
            warnings.append("Audio is shorter than %.0f s: the model cannot judge it." % MIN_SECONDS)
        elif rms_db < SILENCE_DB:
            verdict = "no_speech"
            warnings.append("Audio is almost silent: nothing to judge.")
        if clipped > 0.01:
            warnings.append("The audio is clipped (very loud); the result is less reliable.")
        if dur < 2.0 and verdict not in ("too_short", "no_speech"):
            warnings.append("Short audio (under 2 s): the result is less reliable.")
        res = dict(
            label="spoof" if score > self.threshold else "bonafide",
            verdict=verdict,
            warnings=warnings,
            rms_db=rms_db,
            note=("Score close to the decision line: the model is not sure. Real-world, noisy or compressed audio is the "
                  "model's weakest area, so treat the result with care." if verdict == "uncertain"
                  else "Real-world, noisy or compressed audio is the model's weakest area (about 14-18 % EER); studio-quality "
                       "audio is much more reliable."),
            score=score,
            threshold=self.threshold,
            fake_probability_uncalibrated=float(1 / (1 + np.exp(-score))),
            windows=[float(v) for v in s],
            duration_s=len(x) / SR,
            model=self.model_name,
        )
        if explain:
            k = int(np.argmax(np.abs(s - self.threshold)))      # the window the model is most sure about
            res["explained_window"] = k
            res["logmel"], res["saliency"] = self._saliency(wins[k])
        return res


def explanation_figure(res):
    """matplotlib Figure: log-mel, and the same log-mel with the saliency map over it. Needs predict(..., explain=True)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    T = res["logmel"].shape[1] * 0.01
    ext = [0, T, 0, 80]
    ax[0].imshow(res["logmel"], origin="lower", aspect="auto", extent=ext, cmap="magma")
    ax[0].set_title("log-mel spectrogram (window %d)" % res["explained_window"])
    ax[1].imshow(res["logmel"], origin="lower", aspect="auto", extent=ext, cmap="gray")
    ax[1].imshow(res["saliency"], origin="lower", aspect="auto", extent=ext, cmap="jet", alpha=0.45)
    ax[1].set_title("where the model's score is most sensitive")
    ax[1].set_xlabel("seconds")
    for a in ax:
        a.set_ylabel("mel band")
    fig.suptitle("%s  (score %+.2f)" % (res["label"].upper(), res["score"]))
    fig.tight_layout()
    return fig
