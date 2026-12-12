"""Module 1 shared code: front-end (log-mel), LCNN model, cached dataset, EER.
Used by training, evaluation and (later) the predict() function of the backend.
Trained from scratch -- no pretrained weights anywhere.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio


# ----------------------------------------------------------------------------- front-end
class LogMel(nn.Module):
    """waveform (B, T) in [-1, 1]  ->  log-mel (B, 1, n_mels, frames).
    Per-band mean over time is subtracted (standard CMN); nothing else is normalised."""

    def __init__(self, sr=16000, n_fft=512, hop=160, n_mels=80):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)

    def forward(self, wav):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            m = torch.log(self.mel(wav.float()) + 1e-6)
            m = m - m.mean(dim=-1, keepdim=True)
        return m.unsqueeze(1)


# ----------------------------------------------------------------------------- model
class MFM(nn.Module):
    """Max-Feature-Map: split channels in two halves and keep the element-wise max."""

    def forward(self, x):
        a, b = torch.chunk(x, 2, dim=1)
        return torch.max(a, b)


def _mfm_conv(cin, cout, k, pad):
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, padding=pad), MFM())


class LCNN(nn.Module):
    """Light CNN (LCNN) baseline for anti-spoofing, written from scratch."""

    def __init__(self, n_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            _mfm_conv(1, 32, 5, 2), nn.MaxPool2d(2, 2),
            _mfm_conv(32, 32, 1, 0), nn.BatchNorm2d(32),
            _mfm_conv(32, 48, 3, 1), nn.MaxPool2d(2, 2), nn.BatchNorm2d(48),
            _mfm_conv(48, 48, 1, 0), nn.BatchNorm2d(48),
            _mfm_conv(48, 64, 3, 1), nn.MaxPool2d(2, 2),
            _mfm_conv(64, 64, 1, 0), nn.BatchNorm2d(64),
            _mfm_conv(64, 32, 3, 1), nn.BatchNorm2d(32),
            _mfm_conv(32, 32, 1, 0), nn.BatchNorm2d(32),
            _mfm_conv(32, 32, 3, 1), nn.MaxPool2d(2, 2),
        )
        self.fc1 = nn.Linear(64, 128)  # 32 channels: mean-pool + max-pool -> 64
        self.mfm = MFM()
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        h = self.features(x)
        h = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        h = self.mfm(self.fc1(self.drop(h)))
        return self.fc2(self.drop(h))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: re-weights channels using global context."""

    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean(dim=(2, 3)))
        return x * w[:, :, None, None]


class ResSE(nn.Module):
    """Residual block (2 x conv3x3) + SE attention."""

    def __init__(self, cin, cout, stride=(1, 1), se=True):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout) if se else nn.Identity()
        self.skip = None
        if cin != cout or stride != (1, 1):
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        h = self.se(self.b2(self.c2(h)))
        return torch.relu(h + (x if self.skip is None else self.skip(x)))


class OurNet(nn.Module):
    """OUR model: ResNet-SE spectro-temporal CNN -> BiGRU over time -> attention + max pooling.
    CNN catches local spectral artefacts, the BiGRU models how they evolve over time.
    Ablation switches (the default is the full model and its weights are unchanged):
      se=False        no Squeeze-and-Excitation in the residual blocks
      gru=False       the BiGRU is replaced by a per-frame linear layer (no modelling across time)
      pool="mean"     plain mean pooling over time instead of attention + max pooling"""

    def __init__(self, n_classes=2, se=True, gru=True, pool="attmax"):
        super().__init__()
        self.pool = pool
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.body = nn.Sequential(
            ResSE(32, 32, se=se), ResSE(32, 64, (2, 2), se=se), ResSE(64, 64, se=se),
            ResSE(64, 128, (2, 2), se=se), ResSE(128, 128, (2, 1), se=se))
        if gru:
            self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        else:
            self.proj = nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True))
        if pool == "attmax":
            self.att = nn.Linear(128, 1)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(256 if pool == "attmax" else 128, n_classes)

    def forward(self, x):
        h = self.body(self.stem(x)).mean(dim=2).transpose(1, 2)  # (B, time, 128)
        h = self.gru(h)[0] if hasattr(self, "gru") else self.proj(h)  # (B, time, 128)
        if self.pool == "attmax":
            a = torch.softmax(self.att(h).squeeze(-1), dim=1)
            h = torch.cat([(h * a.unsqueeze(-1)).sum(dim=1), h.amax(dim=1)], dim=1)
        else:
            h = h.mean(dim=1)
        return self.out(self.drop(h))


MODELS = {
    "lcnn": lambda: LCNN(),
    "ours": lambda: OurNet(),
    "ours_nose": lambda: OurNet(se=False),
    "ours_nogru": lambda: OurNet(gru=False),
    "ours_nopool": lambda: OurNet(pool="mean"),
}


def build_model(name="lcnn"):
    return MODELS[name]()


def spoof_score(logits):
    """Higher = more likely FAKE."""
    return (logits[:, 1] - logits[:, 0]).float()


# ----------------------------------------------------------------------------- data
class CachedSet(torch.utils.data.Dataset):
    """Reads <name>_wave.npy / <name>_meta.csv written by the cache scripts.
    idx (optional) = only these rows of the cache (used for speaker-disjoint subsets)."""

    def __init__(self, name, cache_dir, idx=None):
        self.npy = str(Path(cache_dir) / f"{name}_wave.npy")
        meta = pd.read_csv(Path(cache_dir) / f"{name}_meta.csv")
        self.rows = np.arange(len(meta)) if idx is None else np.asarray(idx, dtype=np.int64)
        self.meta = meta.iloc[self.rows].reset_index(drop=True)
        self.y = self.meta["y"].to_numpy()
        self.wave = None  # opened lazily inside each DataLoader worker

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.wave is None:
            self.wave = np.load(self.npy, mmap_mode="r")
        x = self.wave[self.rows[i]].astype(np.float32) / 32768.0
        return torch.from_numpy(x), int(self.y[i])


def open_set(name, cache_dir):
    """name = a cache name (la_eval, itw, dfadd, ...) or lums_train / lums_dev / lums_test
    (speaker-disjoint parts of the LUMS Urdu cache)."""
    if name in ("lums_train", "lums_dev", "lums_test"):
        from fyp.stage2 import lums_split
        return CachedSet("lums", cache_dir, idx=lums_split(cache_dir)[name.split("_")[1]])
    return CachedSet(name, cache_dir)


# ----------------------------------------------------------------------------- metrics
def compute_eer(y, score):
    """Equal Error Rate in [0,1]. y: 1 = spoof, 0 = bonafide. score: higher = more spoof."""
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2:  # only one class present -> EER is undefined
        return float("nan")
    fpr, tpr, _ = roc_curve(y, score)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


@torch.no_grad()
def predict_scores(model, frontend, loader, device, max_batches=None):
    model.eval()
    ys, ss = [], []
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(frontend(x))
        ss.append(spoof_score(logits).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ss)
