"""Training-time augmentation (GPU, batch-wise). Never used at test time.
Waveform: speed, telephone-style band-limit, codec-like (mu-law) quantisation, noise, gain.
Spectrogram: SpecAugment (time + frequency masks).   (Proposal: codec, noise and speed augmentation.)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def _fit(y, T):
    if y.shape[1] >= T:
        return y[:, :T]
    return y.repeat(1, math.ceil(T / y.shape[1]))[:, :T]


def _mask(B, p, dev):
    return (torch.rand(B, device=dev) < p)[:, None]


@torch.no_grad()
def augment_wave(x, p_speed=0.3, p_band=0.2, p_codec=0.2, p_noise=0.5, p_gain=0.5):
    """x: (B, T) float in [-1, 1] at 16 kHz."""
    B, T = x.shape
    dev = x.device
    out = x
    # speed perturbation (changes pitch+tempo a little)
    f = float(torch.empty(1).uniform_(0.9, 1.1))
    y = F.interpolate(out.unsqueeze(1), scale_factor=1.0 / f, mode="linear", align_corners=False).squeeze(1)
    out = torch.where(_mask(B, p_speed, dev), _fit(y, T), out)
    # telephone-like band limit: 16k -> 8k -> 16k  (keeps only 0-4 kHz)
    y = torchaudio.functional.resample(torchaudio.functional.resample(out, 16000, 8000), 8000, 16000)
    out = torch.where(_mask(B, p_band, dev), _fit(y, T), out)
    # codec-like 8-bit mu-law quantisation
    mu = 255.0
    c = torch.sign(out) * torch.log1p(mu * out.abs()) / math.log1p(mu)
    c = torch.round((c + 1) / 2 * 255) / 255 * 2 - 1
    y = torch.sign(c) * (torch.expm1(c.abs() * math.log1p(mu)) / mu)
    out = torch.where(_mask(B, p_codec, dev), y, out)
    # additive noise at random SNR 5..30 dB
    snr = torch.empty(B, 1, device=dev).uniform_(5, 30)
    pw = out.pow(2).mean(dim=1, keepdim=True)
    n = torch.randn_like(out) * torch.sqrt(pw / (10 ** (snr / 10)) + 1e-12)
    out = torch.where(_mask(B, p_noise, dev), out + n, out)
    # random gain -6..+6 dB
    g = 10 ** (torch.empty(B, 1, device=dev).uniform_(-6, 6) / 20)
    out = torch.where(_mask(B, p_gain, dev), out * g, out)
    return out.clamp(-1, 1)


class SpecAug(nn.Module):
    """SpecAugment on log-mel (B, 1, F, T): 2 frequency masks (<=10 bands), 2 time masks (<=40 frames)."""

    def __init__(self, f_param=10, t_param=40, n=2):
        super().__init__()
        self.f = nn.ModuleList([torchaudio.transforms.FrequencyMasking(f_param, iid_masks=True) for _ in range(n)])
        self.t = nn.ModuleList([torchaudio.transforms.TimeMasking(t_param, iid_masks=True) for _ in range(n)])

    @torch.no_grad()
    def forward(self, m):
        for a in list(self.f) + list(self.t):
            m = a(m)
        return m


def _sil_one(x, g, max_lead, max_trail, sr):
    """x: 1-D waveform tensor. Trim its own lead/trail silence, then add a random amount of
    low-level noise (at the clip's own noise floor) before/after, so that silence length carries no label."""
    T = x.numel()
    blk = sr // 100
    m = T // blk
    e = x[: m * blk].reshape(m, blk).pow(2).mean(1).add(1e-12).sqrt()
    db = 20 * torch.log10(e / e.max().clamp_min(1e-9))
    keep = (db > -40.0).nonzero().flatten()
    if keep.numel() == 0:
        return x
    a = max(int(keep[0]) - 5, 0) * blk
    b = min(int(keep[-1]) + 6, m) * blk
    core = x[a:b]
    floor = e.kthvalue(max(1, int(0.1 * m))).values
    def pad(k):
        return torch.randn(int(k), device=x.device, generator=g) * floor
    lead = pad(float(torch.rand(1, generator=g, device=x.device)) * max_lead * sr)
    trail = pad(float(torch.rand(1, generator=g, device=x.device)) * max_trail * sr)
    y = torch.cat([lead, core, trail])
    if y.numel() >= T:
        return y[:T]
    return torch.cat([y, pad(T - y.numel())])


def silence_aug(x, p=0.7, max_lead=1.0, max_trail=0.3, sr=16000):
    """Batch (B,T) -> (B,T). With prob p each clip gets random leading/trailing silence (training only)."""
    g = torch.Generator(device=x.device)
    g.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
    out = x.clone()
    for i in range(x.shape[0]):
        if float(torch.rand(1, generator=g, device=x.device)) < p:
            out[i] = _sil_one(x[i].float(), g, max_lead, max_trail, sr).to(x.dtype)
    return out
