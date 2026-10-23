"""Train one model on cached log-mel features, with early stopping on validation loss.

Augmentation is SpecAugment-style (time and frequency masks) plus a random time shift of up to
100 ms. By default there is no background-noise mixing, so the test-time noise sweep measures
generalisation. With noise=True (phase 2), training mixes in only data.TRAIN_NOISES (waveform domain,
then log-mel on the GPU); the sweep on data.HELDOUT_NOISES stays an honest test.
With stream=True (phase 3, implies noise), each clip becomes a 1 s window cut from a longer stretch of audio, so
the word can sit anywhere in it, and a 36th class "none" is trained on windows holding at most a fifth of a word
or only noise. That is what a sliding-window detector sees (see stream.py).

Weights are saved as safetensors next to a JSON config (architecture, hyper-parameters, metrics,
data split) - nothing is pickled, and loading is strict.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from . import config, data, features, models, tracking

# patience 0 = run the whole one-cycle schedule and keep the best epoch. Stopping early cuts the schedule off
# before its low-learning-rate end (pet-cnn: patience 5 under a 60-epoch cosine schedule stopped at epoch 14).
DEFAULTS = {"epochs": 30, "batch_size": 256, "lr": 3e-3, "weight_decay": 1e-2, "patience": 0,
            "time_mask": 20, "freq_mask": 8, "shift_frames": 10,
            "noise_p": 0.8, "noise_snr_db": [0.0, 20.0],       # used only by noise=True
            "stream_none_edge": 0.15, "stream_none_noise": 0.15,  # used only by stream=True: share of "none" windows
            "stream_max_partial": 0.2,
            "neg_p": 0.25}                                        # used only by negatives=True: share of "none" pieces

NONE_NAME = "_none_"


def device(require_cuda: bool = False):
    if require_cuda and not torch.cuda.is_available():
        raise SystemExit("--device cuda but no GPU is visible")
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except RuntimeError as e:          # e.g. driver/library mismatch until a reboot
            print(f"CUDA unusable ({e}); falling back to CPU")
    return torch.device("cpu")


def seed_all(seed: int = config.SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(x: torch.Tensor, hp, gen: torch.Generator) -> torch.Tensor:
    """x: (B, M, T) log-mel. Random shift, one time mask and one frequency mask per clip."""
    b, m, t = x.shape
    floor = x.amin(dim=(1, 2), keepdim=True)
    shifts = torch.randint(-hp["shift_frames"], hp["shift_frames"] + 1, (b,), generator=gen)
    idx = (torch.arange(t)[None, :] - shifts[:, None])                     # (B, T)
    valid = (idx >= 0) & (idx < t)
    x = torch.where(valid[:, None, :], x.gather(2, idx.clamp(0, t - 1)[:, None, :].expand(b, m, t)), floor)
    tw = torch.randint(0, hp["time_mask"] + 1, (b,), generator=gen)
    t0 = (torch.rand(b, generator=gen) * (t - tw)).long()
    fw = torch.randint(0, hp["freq_mask"] + 1, (b,), generator=gen)
    f0 = (torch.rand(b, generator=gen) * (m - fw)).long()
    tt, ff = torch.arange(t)[None, :], torch.arange(m)[None, :]
    tmask = (tt >= t0[:, None]) & (tt < (t0 + tw)[:, None])
    fmask = (ff >= f0[:, None]) & (ff < (f0 + fw)[:, None])
    return torch.where(tmask[:, None, :] | fmask[:, :, None], floor, x)


def fit_norm(model, x_train: np.ndarray):
    """Per-mel-band mean/std from the training set, stored in the model's buffers."""
    sample = np.asarray(x_train[:: max(1, len(x_train) // 20000)], dtype=np.float32)
    model.norm.mean.copy_(torch.from_numpy(sample.mean(axis=(0, 2))))
    model.norm.std.copy_(torch.from_numpy(sample.std(axis=(0, 2)) + 1e-5))


@torch.no_grad()
def predict(model, x, dev, batch=1024):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.asarray(x[i:i + batch], dtype=np.float32)).to(dev)
        out.append(model(xb).float().cpu())
    return torch.cat(out)


def train(arch: str, split: str = "official", run: str | None = None, limit: int | None = None,
          require_cuda: bool = False, seed: int = config.SEED, noise: bool = False, stream: bool = False,
          holdout: bool = False, negatives: bool = False, **overrides):
    """Train `arch` on the `split` caches (official = speaker-disjoint, leaky = random clips).
    seed: weights init, batch order and augmentation. noise: mix data.TRAIN_NOISES into training clips.
    holdout: leave data.HOLDOUT_WORDS out of training and validation (phase 4). negatives: add a "none" class trained on
    1 s pieces of LibriSpeech train-clean-100 sentences without commands (phase 5). stream, holdout, negatives imply noise."""
    noise = noise or stream or holdout or negatives
    vocab = [w for w in config.WORDS if not (holdout and w in data.HOLDOUT_WORDS)]
    if stream or negatives:
        vocab.append(NONE_NAME)
    hp = {**DEFAULTS, **overrides, "seed": seed, "noise": list(data.TRAIN_NOISES) if noise else None,
          "stream": stream, "holdout": list(data.HOLDOUT_WORDS) if holdout else None, "negatives": negatives,
          "vocab": vocab, "n_classes": len(vocab)}
    run = run or f"{arch}-{split}"
    seed_all(seed)
    dev = device(require_cuda)
    xtr, ytr = features.load_cache(f"{split}-train")
    xva, yva = features.load_cache(f"{split}-val")
    if limit:                                   # smoke tests: a seeded random subset (caches are sorted by word)
        rng = np.random.default_rng(config.SEED)
        tr_i = np.sort(rng.choice(len(ytr), min(limit, len(ytr)), replace=False))
        va_i = np.sort(rng.choice(len(yva), min(limit // 4, len(yva)), replace=False))
    else:
        tr_i, va_i = np.arange(len(ytr)), np.arange(len(yva))
    if holdout:                                 # drop the held-out words, renumber the rest into the model's vocab
        keep = [config.LABEL[w] for w in vocab if w in config.LABEL]
        tr_i, va_i = tr_i[np.isin(ytr[tr_i], keep)], va_i[np.isin(yva[va_i], keep)]
    remap = np.full(len(config.WORDS), -1)
    remap[[config.LABEL[w] for w in vocab if w in config.LABEL]] = np.arange(sum(w in config.LABEL for w in vocab))
    xtr, ytr, xva, yva = xtr[tr_i], remap[ytr[tr_i]], xva[va_i], remap[yva[va_i]]
    waves = None
    if noise:                                   # int16 waveforms in RAM (~2.7 GB for the full set)
        waves = np.asarray(features.load_wave_cache(f"{split}-train")[tr_i])
        assert len(waves) == len(ytr)
    xtr = np.asarray(xtr)                       # float16 in RAM (~0.7 GB for the full set)
    model = models.build(arch, n_classes=hp["n_classes"])
    fit_norm(model, xtr)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    steps = hp["epochs"] * int(np.ceil(len(xtr) / hp["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    gen = torch.Generator().manual_seed(seed)
    if stream:
        batch_x, ytr = _stream_batch(waves, ytr, hp, gen, dev)
    elif negatives:
        batch_x, ytr = _negatives_batch(waves, ytr, hp, gen, dev)
    else:
        batch_x = _clean_batch(xtr, hp, gen, dev) if waves is None else _noisy_batch(waves, hp, gen, dev)
    t_start = time.time()
    with tracking.run(run, {"arch": arch, "split": split, "device": dev.type, "limit": limit, "seed": seed,
                            "noise": bool(noise), "stream": stream, "holdout": holdout, "negatives": negatives}) as tr:
        tr.params({**hp, "params": models.n_params(model), "n_train": len(xtr), "n_val": len(xva)})
        best, best_state, history = _epochs(model, batch_x, ytr, xva, yva, hp, dev, run, opt, sched, loss_fn,
                                            gen, t_start, tr)
        tr.metrics({"best_val_loss": best, "train_seconds": time.time() - t_start})
    model.load_state_dict(best_state)
    meta = {"run": run, "arch": arch, "split": split, "hp": hp, "params": models.n_params(model),
            "device": dev.type, "train_seconds": time.time() - t_start, "history": history,
            "n_train": int(len(xtr)), "n_val": int(len(xva))}
    save(model.cpu(), meta)
    return model, meta


def _clean_batch(xtr, hp, gen, dev):
    return lambda idx: augment(torch.from_numpy(xtr[idx].astype(np.float32)), hp, gen).to(dev)


def _noisy_batch(waves, hp, gen, dev):
    """Waveform -> + training noise -> log-mel on `dev` -> the same shift/mask augmentation as clean training."""
    noises = [torch.from_numpy(data.noises()[k]).to(dev) for k in data.TRAIN_NOISES]
    snr = tuple(hp["noise_snr_db"])

    def make(idx):
        wb = torch.from_numpy(waves[idx].astype(np.float32) / 32768).to(dev)
        wb = features.mix_noise_batch(wb, noises, snr, hp["noise_p"], gen)
        return augment(features.logmel_torch(wb).cpu(), hp, gen).to(dev)
    return make


def word_extent(waves: np.ndarray, below_peak_db=30.0, chunk=8192) -> np.ndarray:
    """(N, 2) first/last sample of each clip's word: 10 ms frames within `below_peak_db` of the clip's loudest."""
    out = np.empty((len(waves), 2), np.int64)
    for i in range(0, len(waves), chunk):
        w = torch.from_numpy(np.asarray(waves[i:i + chunk], dtype=np.float32))
        e = 10 * torch.log10(w.reshape(len(w), -1, config.HOP).pow(2).mean(2) + 1e-10)    # (n, 100)
        on = e >= e.amax(1, keepdim=True) - below_peak_db
        idx = torch.arange(on.shape[1])
        first = torch.where(on, idx, on.shape[1]).amin(1)
        last = torch.where(on, idx, -1).amax(1)
        out[i:i + chunk, 0] = (first * config.HOP).numpy()
        out[i:i + chunk, 1] = ((last + 1) * config.HOP).numpy()
    return out


def stream_windows(wb: torch.Tensor, extent: torch.Tensor, kind: torch.Tensor, max_partial: float,
                   gen: torch.Generator) -> torch.Tensor:
    """Cut a 1 s window from [1 s silence | clip | 1 s silence] for each clip in the batch.
    kind 0: the whole word inside, anywhere. 1: at most `max_partial` of the word, at its start or end. 2: none of it."""
    b, n = wb.shape
    dev = wb.device
    canvas = torch.zeros(b, 3 * n, device=dev)
    canvas[:, n:2 * n] = wb
    on, off = extent[:, 0].float(), extent[:, 1].float()
    part = max_partial * (off - on)
    u = torch.rand(b, generator=gen).to(dev)
    lo = torch.where(kind == 0, off, torch.zeros_like(on))           # kind 0: window start in [off, n + on]
    hi = torch.where(kind == 0, n + on, torch.zeros_like(on))
    head = torch.rand(b, generator=gen).to(dev) < 0.5                  # kind 1: keep the head or the tail
    lo = torch.where((kind == 1) & head, (on + part - n / 2).clamp(min=0), lo)
    hi = torch.where((kind == 1) & head, on + part, hi)
    lo = torch.where((kind == 1) & ~head, n + off - part, lo)
    hi = torch.where((kind == 1) & ~head, (n + off - part + n / 2).clamp(max=2 * n), hi)
    lo = torch.where(kind == 2, torch.zeros_like(on), lo)            # kind 2: the silent first second, so noise only
    hi = torch.where(kind == 2, torch.zeros_like(on), hi)
    start = (lo + u * (hi - lo)).long().clamp(0, 2 * n)
    idx = start[:, None] + torch.arange(n, device=dev)[None, :]
    return canvas.gather(1, idx)


def _stream_batch(waves, ytr, hp, gen, dev):
    """Stream-aware batches: windows from stream_windows(), then training noise at an SNR set by the clip's own
    speech level (so noise-only windows get the same bed a stream would), then log-mel and augmentation.
    Returns the batch maker and a label array; each make(idx) call writes that batch's labels (the word, or
    config.NONE) into it, since a clip's window kind is drawn afresh every epoch."""
    noises = [torch.from_numpy(data.noises()[k]).to(dev) for k in data.TRAIN_NOISES]
    extent = torch.from_numpy(word_extent(waves))
    lo_db, hi_db = hp["noise_snr_db"]
    labels = np.array(ytr, dtype=np.int64, copy=True)

    def make(idx):
        b = len(idx)
        wb = torch.from_numpy(waves[idx].astype(np.float32) / 32768).to(dev)
        r = torch.rand(b, generator=gen)
        kind = torch.zeros(b, dtype=torch.long)
        kind[r < hp["stream_none_edge"] + hp["stream_none_noise"]] = 1
        kind[r < hp["stream_none_noise"]] = 2
        labels[idx] = np.where(kind.numpy() == 0, ytr[idx], hp["vocab"].index(NONE_NAME))
        ps = wb.pow(2).mean(1) + 1e-10
        win = stream_windows(wb, extent[idx].to(dev), kind.to(dev), hp["stream_max_partial"], gen)
        which = torch.randint(0, len(noises), (b,), generator=gen)
        bed = torch.empty_like(win)
        for i in range(b):
            nz = noises[int(which[i])]
            s0 = int(torch.randint(0, len(nz) - win.shape[1], (1,), generator=gen))
            bed[i] = nz[s0:s0 + win.shape[1]]
        snr = lo_db + (hi_db - lo_db) * torch.rand(b, generator=gen)
        on = (torch.rand(b, generator=gen) < hp["noise_p"]).float()
        gain = torch.sqrt(ps / ((bed.pow(2).mean(1) + 1e-10) * 10 ** (snr.to(dev) / 10))) * on.to(dev)
        return augment(features.logmel_torch(win + bed * gain[:, None]).cpu(), hp, gen).to(dev)
    return make, labels


def _negatives_batch(waves, ytr, hp, gen, dev):
    """Like _noisy_batch, but each clip is replaced, with probability neg_p, by a random 1 s piece of LibriSpeech
    (features.load_negatives) scaled to that clip's power, labelled "none". Writes each batch's labels into the
    returned array, as _stream_batch does."""
    noises = [torch.from_numpy(data.noises()[k]).to(dev) for k in data.TRAIN_NOISES]
    neg = features.load_negatives()
    snr = tuple(hp["noise_snr_db"])
    none = hp["vocab"].index(NONE_NAME)
    labels = np.array(ytr, dtype=np.int64, copy=True)

    def make(idx):
        b = len(idx)
        wb = torch.from_numpy(waves[idx].astype(np.float32) / 32768).to(dev)
        swap = (torch.rand(b, generator=gen) < hp["neg_p"]).numpy()
        if swap.any():
            pick = np.sort(torch.randint(0, len(neg), (int(swap.sum()),), generator=gen).numpy())
            nb = torch.from_numpy(neg[pick].astype(np.float32) / 32768).to(dev)
            ps = wb[torch.from_numpy(swap).to(dev)].pow(2).mean(1, keepdim=True) + 1e-10
            nb = nb * torch.sqrt(ps / (nb.pow(2).mean(1, keepdim=True) + 1e-10))
            wb[torch.from_numpy(swap).to(dev)] = nb
        labels[idx] = np.where(swap, none, ytr[idx])
        wb = features.mix_noise_batch(wb, noises, snr, hp["noise_p"], gen)
        return augment(features.logmel_torch(wb).cpu(), hp, gen).to(dev)
    return make, labels


def vocab(meta: dict) -> list:
    """Class names in model output order (older runs: the 35 words, plus "none" for stream-aware ones)."""
    hp = meta.get("hp", {})
    if hp.get("vocab"):
        return hp["vocab"]
    return list(config.WORDS) + ([NONE_NAME] if hp.get("n_classes", len(config.WORDS)) > len(config.WORDS) else [])


def _epochs(model, batch_x, ytr, xva, yva, hp, dev, run, opt, sched, loss_fn, gen, t_start, tr):
    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(hp["epochs"]):
        model.train()
        order = torch.randperm(len(ytr), generator=gen).numpy()
        tot, n = 0.0, 0
        for i in range(0, len(order), hp["batch_size"]):
            idx = np.sort(order[i:i + hp["batch_size"]])
            xb = batch_x(idx)                       # first: in stream mode this also sets ytr[idx]
            yb = torch.from_numpy(ytr[idx]).to(dev)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(idx), n + len(idx)
        logits = predict(model, xva, dev)
        vloss = float(nn.functional.cross_entropy(logits, torch.from_numpy(yva)))
        vacc = float((logits.argmax(1).numpy() == yva).mean())
        history.append({"epoch": epoch + 1, "train_loss": tot / n, "val_loss": vloss, "val_acc": vacc})
        tr.metrics({"train_loss": tot / n, "val_loss": vloss, "val_acc": vacc, "lr": sched.get_last_lr()[0]},
                   step=epoch + 1)
        print(f"[{run}] epoch {epoch + 1:2d}  train {tot / n:.3f}  val {vloss:.3f}  acc {vacc:.3f}  ({time.time() - t_start:.0f}s)")
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if hp["patience"] and bad >= hp["patience"]:
                print(f"[{run}] early stop; best val loss {best:.3f}")
                break
    return best, best_state, history


def save(model, meta):
    out = config.MODELS / meta["run"]
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out / "model.safetensors")
    (out / "config.json").write_text(json.dumps(meta, indent=1))
    return out


def load(run: str):
    """Rebuild the architecture from config.json and load safetensors strictly (no pickle)."""
    d = config.MODELS / run
    meta = json.loads((d / "config.json").read_text())
    model = models.build(meta["arch"], n_classes=meta.get("hp", {}).get("n_classes", len(config.WORDS)))
    model.load_state_dict(load_file(d / "model.safetensors"), strict=True)
    return model.eval(), meta
