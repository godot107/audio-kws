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

# Out-of-vocabulary speech for the streaming test: LibriSpeech read audiobooks (Panayotov et al. 2015, CC BY 4.0).
# Only used as "things the device should ignore"; sha256 from torchaudio's LIBRISPEECH dataset.
LIBRI = DATA / "raw" / "librispeech"
LIBRI_SUBSETS = {
    "dev-clean": "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3",
    "test-clean": "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23",
}
LIBRI_URL = "https://www.openslr.org/resources/12/{}.tar.gz"
# Hard negatives for training (phase 5): different speakers from dev/test-clean, so the unfamiliar-speech test stays honest.
LIBRI_TRAIN = {"train-clean-100": "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2"}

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
