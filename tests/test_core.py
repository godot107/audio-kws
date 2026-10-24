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


def test_mix_noise_batch_hits_target_snr_and_respects_p():
    g = torch.Generator().manual_seed(0)
    waves = torch.randn(64, config.CLIP)
    noise = [torch.randn(5 * config.CLIP) * 3]
    mixed = features.mix_noise_batch(waves, noise, (10.0, 10.0), 1.0, g)
    added = mixed - waves
    snr = 10 * torch.log10(waves.pow(2).mean(1) / added.pow(2).mean(1))
    assert torch.allclose(snr, torch.full_like(snr, 10.0), atol=1e-3)
    assert torch.equal(features.mix_noise_batch(waves, noise, (0.0, 20.0), 0.0, g), waves)


def test_logmel_torch_matches_cached_front_end():
    w = np.random.default_rng(1).normal(scale=0.1, size=(2, config.CLIP)).astype(np.float32)
    assert np.allclose(features.logmel_torch(torch.from_numpy(w)).numpy(), features.logmel(w), atol=1e-4)


def test_training_noises_are_disjoint_from_heldout():
    assert not set(data.TRAIN_NOISES) & set(data.HELDOUT_NOISES)
    assert len(data.TRAIN_NOISES) == len(data.HELDOUT_NOISES) == 3


def test_stream_detect_and_score():
    from kws import stream
    cmd_idx = np.array([config.LABEL[c] for c in stream.COMMANDS])
    yes, bed = config.LABEL["yes"], config.LABEL["bed"]
    post = np.full((60, len(config.WORDS)), 0.0)
    post[:, bed] = 1.0
    post[10:14] = 0; post[10:14, yes] = 1.0          # windows ending 2.0-2.3 s: "yes"
    post[40:42] = 0; post[40:42, yes] = 1.0          # windows ending 5.0-5.1 s: a false "yes" during "bed"
    dets = stream.detect(stream.smooth(post, k=1), 0.9, cmd_idx)
    assert [round(t, 1) for t, _ in dets] == [2.0, 5.0]       # refractory swallows 2.1-2.3
    ev = pd.DataFrame({"word": ["yes", "bed"], "start": [1.5, 4.5], "end": [2.5, 5.5]})
    s = stream.score(dets, ev)
    assert (s["commands"], s["hits"], s["other_word"], s["pause"], s["wrong_command"]) == (1, 1, 1, 0, 0)
    assert stream.score([(9.0, "yes")], ev)["pause"] == 1


def test_stream_smooth_is_causal_mean():
    from kws import stream
    x = np.arange(5, dtype=float)[:, None]
    assert stream.smooth(x, k=3)[:, 0].tolist() == [0, 0.5, 1, 2, 3]


def test_word_extent_finds_the_burst():
    w = np.zeros((1, config.CLIP), np.float32)
    w[0, 4000:8000] = 0.5
    on, off = train.word_extent(w)[0]
    assert 3840 <= on <= 4000 and 8000 <= off <= 8160


def test_stream_windows_kinds():
    n = config.CLIP
    wb = torch.zeros(300, n)
    wb[:, 6000:10000] = 1.0
    ext = torch.tensor([[6000, 10000]] * 300)
    gen = torch.Generator().manual_seed(0)
    inside = lambda win: win.sum(1) / 4000
    k0 = train.stream_windows(wb, ext, torch.zeros(300, dtype=torch.long), 0.2, gen)
    assert torch.allclose(inside(k0), torch.ones(300))                     # whole word, somewhere
    assert k0.argmax(1).float().std() > 1000                                # ...at varied positions
    k1 = train.stream_windows(wb, ext, torch.ones(300, dtype=torch.long), 0.2, gen)
    assert (inside(k1) <= 0.2 + 1e-3).all() and (inside(k1) > 0).any()
    k2 = train.stream_windows(wb, ext, torch.full((300,), 2), 0.2, gen)
    assert (k2 == 0).all()


def test_vocab_defaults_for_older_runs():
    assert train.vocab({"hp": {}}) == list(config.WORDS)
    assert train.vocab({"hp": {"n_classes": 36}})[-1] == train.NONE_NAME
    assert train.vocab({"hp": {"vocab": ["yes", "no"]}}) == ["yes", "no"]
    assert "bed" in data.HOLDOUT_WORDS and not set(data.HOLDOUT_WORDS) & set(__import__("kws.stream").stream.COMMANDS)


def test_ami_segments_cut_banned_and_truncated_words(tmp_path, monkeypatch):
    import zipfile
    xml = ('<?xml version="1.0"?><nite:root xmlns:nite="http://nite.sourceforge.net/">'
           '<w starttime="0.0" endtime="0.5">we</w><w starttime="0.5" endtime="1.0">should</w>'
           '<w starttime="1.0" endtime="1.0" punc="true">,</w>'
           '<w starttime="1.2" endtime="1.6">stop</w>'             # banned: cut 0.7-2.1
           '<w starttime="2.0" endtime="4.5">eventually</w>'
           '<w starttime="10.0" endtime="10.3" trunc="true">sto</w>'  # cut-off word: cut 9.5-10.8
           '<w starttime="10.3" endtime="12.0">anyway</w>'
           '<w starttime="20.0" endtime="20.5">hi</w></nite:root>')  # shorter than 1 s: dropped
    with zipfile.ZipFile(tmp_path / "ami_public_manual_1.6.2.zip", "w") as z:
        z.writestr("words/XX0001a.A.words.xml", xml)
    monkeypatch.setattr(config, "AMI", tmp_path)
    monkeypatch.setattr(config, "AMI_MEETINGS", ["XX0001a"])
    from kws import stream
    segs = [(a, b) for _, a, b in stream.ami_segments()]
    assert segs == [(2.1, 4.5), (10.8, 12.0)]
