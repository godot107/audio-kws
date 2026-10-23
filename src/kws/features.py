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


def build_wave_cache(df, name: str, batch=4096):
    """Write data/features/<name>-wave.npy: raw 1 s clips as int16 (lossless for 16-bit WAV), same row order
    as the log-mel cache. Used only for noise-augmented training, which mixes noise into the waveform."""
    out = config.FEATURES / f"{name}-wave.npy"
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.int16, shape=(len(df), config.CLIP))
    paths = df["path"].tolist()
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(paths), batch):
            waves = np.stack(list(pool.map(data.load_wav, paths[i:i + batch])))
            arr[i:i + batch] = np.clip(np.round(waves * 32768), -32768, 32767).astype(np.int16)
    arr.flush()
    return out


def load_wave_cache(name: str):
    return np.load(config.FEATURES / f"{name}-wave.npy", mmap_mode="r", allow_pickle=False)


def mix_noise_batch(waves: torch.Tensor, noises: list[torch.Tensor], snr_db: tuple[float, float], p: float,
                    gen: torch.Generator) -> torch.Tensor:
    """Training-time version of add_noise, for a batch on any device. Each clip, with probability p, gets a random
    1 s slice of a random recording from `noises` at an SNR drawn uniformly from snr_db (waveform power, as in
    the test sweep)."""
    b, n = waves.shape
    dev = waves.device
    which = torch.randint(0, len(noises), (b,), generator=gen)
    slices = torch.empty_like(waves)
    for i in range(b):
        nz = noises[int(which[i])]
        start = int(torch.randint(0, len(nz) - n, (1,), generator=gen))
        slices[i] = nz[start:start + n]
    snr = snr_db[0] + (snr_db[1] - snr_db[0]) * torch.rand(b, generator=gen)
    on = (torch.rand(b, generator=gen) < p).float()
    ps = waves.pow(2).mean(1) + 1e-10
    pn = slices.pow(2).mean(1) + 1e-10
    gain = torch.sqrt(ps / (pn * 10 ** (snr.to(dev) / 10))) * on.to(dev)
    return waves + slices * gain[:, None]


_MEL_DEV: dict = {}


@torch.no_grad()
def logmel_torch(waves: torch.Tensor) -> torch.Tensor:
    """Same front end as logmel(), on the tensor's device (GPU during noise-augmented training)."""
    key = str(waves.device)
    if key not in _MEL_DEV:
        _MEL_DEV[key] = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.SR, n_fft=config.N_FFT, hop_length=config.HOP, n_mels=config.N_MELS,
            center=True).to(waves.device)
    return torch.log(_MEL_DEV[key](waves) + 1e-6)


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


def build_negatives(n=120_000, seed=config.SEED, name="libri-neg"):
    """int16 (n, 16000) cache of random 1 s pieces of LibriSpeech train-clean-100 sentences that contain no command
    or sound-alike (stream.OOV_BAN), skipping near-silent pieces. Training negatives only (phase 5)."""
    import soundfile as sf
    from . import stream
    utts = stream.oov_utterances(config.LIBRI / "LibriSpeech" / "train-clean-100")
    rng = np.random.default_rng(seed)
    per = int(np.ceil(n / len(utts)))
    out = np.zeros((n, config.CLIP), np.int16)
    k = 0
    for i in rng.permutation(len(utts)):
        x, sr = sf.read(utts[i], dtype="float32")
        assert sr == config.SR
        if len(x) < config.CLIP:
            continue
        for s0 in rng.integers(0, len(x) - config.CLIP + 1, per):
            piece = x[s0:s0 + config.CLIP]
            if np.mean(piece ** 2) < 1e-6:          # mostly silence: not a useful negative
                continue
            out[k] = np.clip(piece * 32767, -32768, 32767).astype(np.int16)
            k += 1
            if k == n:
                break
        if k == n:
            break
    out = out[:k]
    np.save(config.FEATURES / f"{name}-wave.npy", out)
    return k


def load_negatives(name="libri-neg"):
    return np.load(config.FEATURES / f"{name}-wave.npy", mmap_mode="r", allow_pickle=False)
