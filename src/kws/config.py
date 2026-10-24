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

# Conversational speech for the streaming test: AMI Meeting Corpus (Carletta et al. 2005, CC BY 4.0), the 16 meetings
# of its standard ASR test set, headset mix (16 kHz). Only used as "things to ignore". AMI publishes no checksums:
# AMI_SHA256 is pinned from our first download (2026-10-23) and checked on every later one.
AMI = DATA / "raw" / "ami"
AMI_MEETINGS = [f"{s}{p}" for s in ("ES2004", "IS1009", "TS3003", "EN2002") for p in "abcd"]
AMI_WAV_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav"
AMI_ANNOT_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AMI_SHA256 = {
    "ES2004a.Mix-Headset.wav": "3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f",
    "ES2004b.Mix-Headset.wav": "ad0cf07c42b1694ccf7bea8f1a37348d9cfab194787abc7d050b29ba56e365c8",
    "ES2004c.Mix-Headset.wav": "47dc9bd2e3b1d174842091ae9e1fe765218f0c87658b17d6469c404e03ec2ac5",
    "ES2004d.Mix-Headset.wav": "3cfce3297ebb7faeb53c02727eea5e9f2c76e9ed4b62db3b03d73e66836e91f3",
    "IS1009a.Mix-Headset.wav": "6eb5a0ede0d9e72794f976ce7bea5b78133eae969f99b4c5418b43c2468d25b1",
    "IS1009b.Mix-Headset.wav": "07c2891ae6ad7c507b2a4f15b2dcd0a2343491df9e4e6a58f9db0d0b2c5e1382",
    "IS1009c.Mix-Headset.wav": "f317910070db0f2649315decbb34686d648bbe9dc3f7576710184f4d572bdbcc",
    "IS1009d.Mix-Headset.wav": "470440114ee2ed076cfc77c53136ad5d3af500d8a5a6ca36755e83534f5ca4ea",
    "TS3003a.Mix-Headset.wav": "b6ce59ff735c234afdd94b13744aa26f6785af746170543fd03b33160e920a6d",
    "TS3003b.Mix-Headset.wav": "0c94f3a09ab747caa7714efe8852f5ff37d36cf272b75709344991df1aa266ca",
    "TS3003c.Mix-Headset.wav": "b9f455870e8cb0ba765523a1767cc366775ab7e5e3eabf37d9c91289e5a1a70a",
    "TS3003d.Mix-Headset.wav": "ece4a41c37c1092c737d1dfe313afb18248364625991f745fed4b372c3c67eb3",
    "EN2002a.Mix-Headset.wav": "a15017d0d3c871866971ee178052a0ce3a7e44d6fbf89fc23dcab326511b65f5",
    "EN2002b.Mix-Headset.wav": "50e2c8e4737850c4bf3cc24e7087c755e1c733cd91822106afd0df485ba64893",
    "EN2002c.Mix-Headset.wav": "a057708b3adb553f709fcde97d2af8e0455076bc3f88c250975227433d6e0270",
    "EN2002d.Mix-Headset.wav": "6aa99d9d71cb695ea699d6be277f78eff68e847c93560031486eba9f18164ebe",
    "ami_public_manual_1.6.2.zip": "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d",
}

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
