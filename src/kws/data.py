"""Download, extract, index and split Speech Commands v0.02.

The official validation/testing lists assign each *speaker* to one split (a hash of the speaker
id), so no voice is in both train and test. `leaky_split` deliberately ignores that and splits
clips at random with the same sizes: the contrast shows how much a speaker leak inflates scores.
"""
from __future__ import annotations

import hashlib
import tarfile
import urllib.request

import numpy as np
import pandas as pd
import soundfile as sf

from . import config


def fetch():
    archive = config.DATA / "raw" / "speech_commands_v0.02.tar.gz"
    if not archive.exists() or archive.stat().st_size != config.ARCHIVE_BYTES:
        archive.parent.mkdir(parents=True, exist_ok=True)
        for url in config.URLS:
            try:
                print("downloading", url)
                req = urllib.request.Request(url, headers={"User-Agent": "audio-kws/0.1"})
                part = archive.with_suffix(".part")
                with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                part.rename(archive)
                break
            except OSError as e:
                print("  failed:", e)
        if not archive.exists() or archive.stat().st_size != config.ARCHIVE_BYTES:
            raise SystemExit(f"download failed or truncated; fetch it manually from {config.URLS[0]} into {archive}")
    if not (config.RAW / "testing_list.txt").exists():
        config.RAW.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as t:
            t.extractall(config.RAW, filter="data")      # refuses absolute paths / traversal
    return config.RAW


def fetch_librispeech(subsets: dict | None = None):
    """dev-clean + test-clean (~5.4 h each) by default, sha256-checked, safely extracted to config.LIBRI."""
    config.LIBRI.mkdir(parents=True, exist_ok=True)
    for name, sha in (subsets or config.LIBRI_SUBSETS).items():
        if (config.LIBRI / "LibriSpeech" / name).exists():
            continue
        archive = config.LIBRI / f"{name}.tar.gz"
        if not archive.exists():
            url = config.LIBRI_URL.format(name)
            print("downloading", url)
            req = urllib.request.Request(url, headers={"User-Agent": "audio-kws/0.1 (contact@willieman.com)"})
            part = archive.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.rename(archive)
        h = hashlib.sha256()
        with open(archive, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        if h.hexdigest() != sha:
            archive.rename(archive.with_suffix(".bad"))
            raise SystemExit(f"{archive.name}: sha256 mismatch; moved aside, re-run to download again")
        with tarfile.open(archive) as t:
            t.extractall(config.LIBRI, filter="data")
    return config.LIBRI / "LibriSpeech"


def _download(url: str, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "audio-kws/0.1 (contact@willieman.com)"})
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.rename(dest)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def fetch_ami() -> dict:
    """AMI test meetings (headset mix) + word annotations into config.AMI. Checks config.AMI_SHA256 where pinned;
    returns {file name: sha256} so new pins can be copied into config."""
    config.AMI.mkdir(parents=True, exist_ok=True)
    files = {f"{m}.Mix-Headset.wav": config.AMI_WAV_URL.format(m=m) for m in config.AMI_MEETINGS}
    files[config.AMI_ANNOT_URL.rsplit("/", 1)[1]] = config.AMI_ANNOT_URL
    hashes = {}
    for name, url in files.items():
        dest = config.AMI / name
        if not dest.exists():
            print("downloading", url, flush=True)
            _download(url, dest)
        hashes[name] = _sha256(dest)
        want = config.AMI_SHA256.get(name)
        if want and hashes[name] != want:
            dest.rename(dest.with_suffix(dest.suffix + ".bad"))
            raise SystemExit(f"{name}: sha256 mismatch; moved aside, re-run to download again")
    return hashes


def speaker(path: str) -> str:
    return path.split("/")[-1].split("_nohash_")[0]


def index() -> pd.DataFrame:
    """One row per clip: path (relative), word, label, speaker, official split."""
    rel = lambda name: {l.strip() for l in (config.RAW / name).read_text().splitlines() if l.strip()}
    test, val = rel("testing_list.txt"), rel("validation_list.txt")
    rows = []
    for w in config.WORDS:
        for p in sorted((config.RAW / w).glob("*.wav")):
            r = f"{w}/{p.name}"
            rows.append((r, w, config.LABEL[w], speaker(r), "test" if r in test else "val" if r in val else "train"))
    return pd.DataFrame(rows, columns=["path", "word", "label", "speaker", "split"])


def leaky_split(df: pd.DataFrame, seed=config.SEED) -> pd.DataFrame:
    """Random clip-level split with the official sizes: the same speakers land in train and test."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    sizes = df["split"].value_counts()
    order = rng.permutation(len(df))
    split = np.empty(len(df), dtype=object)
    split[order[: sizes["test"]]] = "test"
    split[order[sizes["test"]: sizes["test"] + sizes["val"]]] = "val"
    split[order[sizes["test"] + sizes["val"]:]] = "train"
    out["split"] = split
    return out


def load_wav(rel_path: str) -> np.ndarray:
    """Float32 mono at 16 kHz, zero-padded (centred) or trimmed to exactly 1 s."""
    x, sr = sf.read(config.RAW / rel_path, dtype="float32")
    assert sr == config.SR, (rel_path, sr)
    return fit_length(x)


def fit_length(x: np.ndarray, n=config.CLIP) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    pad = n - len(x)
    return np.pad(x, (pad // 2, pad - pad // 2))


# Noise-augmented training uses three of the six recordings, one from each pair of similar sounds; the other
# three stay unseen, so the sweep on them still measures generalisation.
TRAIN_NOISES = ("doing_the_dishes", "exercise_bike", "white_noise")
HELDOUT_NOISES = ("dude_miaowing", "running_tap", "pink_noise")


# Phase 4: ten of the 25 non-command words, picked at random (seed 42), left out of training entirely, so the stream
# can test unfamiliar words recorded the same way as the rest (separating "unknown word" from "different recording").
HOLDOUT_WORDS = ("bed", "bird", "dog", "forward", "house", "marvin", "seven", "six", "three", "two")


def noises() -> dict[str, np.ndarray]:
    """The six long background-noise recordings. Only TRAIN_NOISES may be used in training."""
    out = {}
    for p in sorted((config.RAW / "_background_noise_").glob("*.wav")):
        x, sr = sf.read(p, dtype="float32")
        out[p.stem] = x if x.ndim == 1 else x.mean(1)
    return out
