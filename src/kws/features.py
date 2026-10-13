"""Log-mel front end, the on-disk feature cache, and MFCC summary stats for the baseline.

Every model sees the same input: a (40 mel x 101 frame) log-mel spectrogram per 1 s clip. The
RNN reads it as a sequence of 101 frames; the CNN as an image; the baseline only as per-band
mean/std (a "bag of frames" with no time order).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torchaudio

from . import config, data

_MEL = torchaudio.transforms.MelSpectrogram(
    sample_rate=config.SR, n_fft=config.N_FFT, hop_length=config.HOP, n_mels=config.N_MELS, center=True)


@torch.no_grad()
def logmel(waves) -> np.ndarray:
    """(N, 16000) float32 -> (N, 40, 101) float32 log-mel."""
    x = torch.as_tensor(np.asarray(waves, dtype=np.float32))
    return torch.log(_MEL(x) + 1e-6).numpy()


def mfcc_stats(feats: np.ndarray) -> np.ndarray:
    """(N, 40, T) log-mel -> (N, 2*N_MFCC) DCT-II cepstra mean/std over time (time order discarded)."""
    n = feats.shape[1]
    k = np.arange(config.N_MFCC)[:, None]
    dct = np.cos(np.pi / n * (np.arange(n)[None, :] + 0.5) * k)          # (N_MFCC, 40)
    c = np.einsum("km,nmt->nkt", dct, feats)
    return np.concatenate([c.mean(2), c.std(2)], axis=1)


def build_cache(df, name: str, batch=2048):
    """Write data/features/<name>.npy (float16 log-mel) and <name>-labels.npy for one split."""
    config.FEATURES.mkdir(parents=True, exist_ok=True)
    out = config.FEATURES / f"{name}.npy"
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(len(df), config.N_MELS, config.N_FRAMES))
    paths = df["path"].tolist()
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(paths), batch):
            waves = list(pool.map(data.load_wav, paths[i:i + batch]))
            arr[i:i + batch] = logmel(np.stack(waves)).astype(np.float16)
    arr.flush()
    np.save(config.FEATURES / f"{name}-labels.npy", df["label"].to_numpy(np.int64))
    return out


def load_cache(name: str):
    x = np.load(config.FEATURES / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(config.FEATURES / f"{name}-labels.npy", allow_pickle=False)
    return x, y


def add_noise(wave: np.ndarray, noise: np.ndarray, snr_db: float, rng) -> np.ndarray:
    """Mix a random 1 s slice of `noise` into `wave` at the given signal-to-noise ratio."""
    start = rng.integers(0, len(noise) - len(wave))
    n = noise[start:start + len(wave)]
    ps, pn = np.mean(wave ** 2) + 1e-10, np.mean(n ** 2) + 1e-10
    return (wave + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))).astype(np.float32)
