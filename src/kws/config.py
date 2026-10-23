"""Single source of truth: paths, dataset registry, and feature parameters."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw" / "sc2"                 # extracted Speech Commands v0.02
FEATURES = DATA / "features"               # log-mel caches (.npy, never pickle)
MODELS = ROOT / "models"                   # safetensors + json config per run
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

URLS = [  # primary, then mirror; size checked after download
    "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
    "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
]
ARCHIVE_BYTES = 2_428_923_189

# The standard V2-35 task: all 35 words, official speaker-disjoint lists (no silence/unknown).
WORDS = sorted([
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five", "follow", "forward", "four",
    "go", "happy", "house", "learn", "left", "marvin", "nine", "no", "off", "on", "one", "right",
    "seven", "sheila", "six", "stop", "three", "tree", "two", "up", "visual", "wow", "yes", "zero",
])
LABEL = {w: i for i, w in enumerate(WORDS)}
NONE = len(WORDS)                          # extra "no whole word here" class, only in stream-aware models (phase 3)

# Audio front end (Warden 2018 / most KWS papers): 1 s at 16 kHz, 25 ms windows, 10 ms hop.
SR = 16_000
CLIP = SR
N_FFT = 400
HOP = 160
N_MELS = 40
N_FRAMES = CLIP // HOP + 1                 # 101
N_MFCC = 20

SEED = 42
