import numpy as np
import pandas as pd
import pytest
import torch

from kws import config, data, evaluate, features, models, train


def test_fit_length_pads_and_trims():
    assert len(data.fit_length(np.ones(12000))) == config.CLIP
    assert len(data.fit_length(np.ones(20000))) == config.CLIP
    x = data.fit_length(np.ones(15998))
    assert x[0] == 0 and x[-1] == 0 and x[1] == 1          # centred padding


def test_speaker_parsing():
    assert data.speaker("yes/0a7c2a8d_nohash_1.wav") == "0a7c2a8d"


def test_leaky_split_keeps_sizes_and_mixes_speakers():
    df = pd.DataFrame({"path": [f"w/s{i % 50}_nohash_{i}.wav" for i in range(1000)],
                       "speaker": [f"s{i % 50}" for i in range(1000)],
                       "split": ["train"] * 800 + ["val"] * 100 + ["test"] * 100})
    lk = data.leaky_split(df)
    assert lk["split"].value_counts().to_dict() == df["split"].value_counts().to_dict()
    shared = set(lk[lk.split == "train"].speaker) & set(lk[lk.split == "test"].speaker)
    assert len(shared) > 10


def test_logmel_shape():
    f = features.logmel(np.zeros((2, config.CLIP), dtype=np.float32))
    assert f.shape == (2, config.N_MELS, config.N_FRAMES) and np.isfinite(f).all()


def test_mfcc_stats_ignore_time_order():
    x = np.random.default_rng(0).normal(size=(3, config.N_MELS, config.N_FRAMES)).astype(np.float32)
    a, b = features.mfcc_stats(x), features.mfcc_stats(evaluate.shuffle_frames(x))
    assert a.shape == (3, 2 * config.N_MFCC) and np.allclose(a, b, atol=1e-4)


def test_add_noise_hits_target_snr():
    rng = np.random.default_rng(0)
    s = rng.normal(size=config.CLIP).astype(np.float32)
    n = rng.normal(size=10 * config.CLIP).astype(np.float32) * 3
    mixed = features.add_noise(s, n, 10.0, np.random.default_rng(1))
    snr = 10 * np.log10(np.mean(s ** 2) / np.mean((mixed - s) ** 2))
    assert snr == pytest.approx(10.0, abs=0.01)


@pytest.mark.parametrize("arch", ["gru", "lstm", "cnn"])
def test_models_forward(arch):
    m = models.build(arch)
    out = m(torch.randn(4, config.N_MELS, config.N_FRAMES))
    assert out.shape == (4, len(config.WORDS))


def test_augment_preserves_shape():
    x = torch.randn(8, config.N_MELS, config.N_FRAMES)
    y = train.augment(x, train.DEFAULTS, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and not torch.equal(x, y)


def test_save_load_roundtrip_is_safetensors(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS", tmp_path)
    m = models.build("gru").eval()
    train.save(m, {"run": "t", "arch": "gru"})
    assert (tmp_path / "t" / "model.safetensors").read_bytes()[:8] != b"\x80\x04\x95"  # not a pickle
    m2, _ = train.load("t")
    x = torch.randn(2, config.N_MELS, config.N_FRAMES)
    assert torch.allclose(m(x), m2(x))


def test_speaker_bootstrap_is_wider_for_clustered_errors():
    correct = np.r_[np.ones(500), np.zeros(500)]
    clustered = np.repeat(np.arange(10), 100)              # each speaker all right or all wrong
    spread = np.tile(np.arange(10), 100)
    w = lambda s: np.diff(evaluate.speaker_bootstrap(correct, s))[0]
    assert w(clustered) > 5 * w(spread)
