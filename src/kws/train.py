"""Train one model on cached log-mel features, with early stopping on validation loss.

Augmentation is SpecAugment-style (time and frequency masks) plus a random time shift of up to
100 ms. By default there is no background-noise mixing, so the test-time noise sweep measures
generalisation. With noise=True (phase 2), training mixes in only data.TRAIN_NOISES (waveform domain,
then log-mel on the GPU); the sweep on data.HELDOUT_NOISES stays an honest test.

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
            "noise_p": 0.8, "noise_snr_db": [0.0, 20.0]}      # used only by noise=True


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
          require_cuda: bool = False, seed: int = config.SEED, noise: bool = False, **overrides):
    """Train `arch` on the `split` caches (official = speaker-disjoint, leaky = random clips).
    seed: weights init, batch order and augmentation. noise: mix data.TRAIN_NOISES into training clips."""
    hp = {**DEFAULTS, **overrides, "seed": seed, "noise": list(data.TRAIN_NOISES) if noise else None}
    run = run or f"{arch}-{split}"
    seed_all(seed)
    dev = device(require_cuda)
    xtr, ytr = features.load_cache(f"{split}-train")
    xva, yva = features.load_cache(f"{split}-val")
    if limit:                                   # smoke tests: a seeded random subset (caches are sorted by word)
        rng = np.random.default_rng(config.SEED)
        tr_i = np.sort(rng.choice(len(ytr), min(limit, len(ytr)), replace=False))
        va_i = np.sort(rng.choice(len(yva), min(limit // 4, len(yva)), replace=False))
        xtr, ytr, xva, yva = xtr[tr_i], ytr[tr_i], xva[va_i], yva[va_i]
    waves = None
    if noise:                                   # int16 waveforms in RAM (~2.7 GB for the full set)
        waves = features.load_wave_cache(f"{split}-train")
        waves = np.asarray(waves[tr_i] if limit else waves)
        assert len(waves) == len(ytr)
    xtr = np.asarray(xtr)                       # float16 in RAM (~0.7 GB for the full set)
    model = models.build(arch)
    fit_norm(model, xtr)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    steps = hp["epochs"] * int(np.ceil(len(xtr) / hp["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    gen = torch.Generator().manual_seed(seed)
    batch_x = _clean_batch(xtr, hp, gen, dev) if waves is None else _noisy_batch(waves, hp, gen, dev)
    t_start = time.time()
    with tracking.run(run, {"arch": arch, "split": split, "device": dev.type, "limit": limit, "seed": seed,
                            "noise": bool(noise)}) as tr:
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


def _epochs(model, batch_x, ytr, xva, yva, hp, dev, run, opt, sched, loss_fn, gen, t_start, tr):
    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(hp["epochs"]):
        model.train()
        order = torch.randperm(len(ytr), generator=gen).numpy()
        tot, n = 0.0, 0
        for i in range(0, len(order), hp["batch_size"]):
            idx = np.sort(order[i:i + hp["batch_size"]])
            xb = batch_x(idx)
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
    model = models.build(meta["arch"])
    model.load_state_dict(load_file(d / "model.safetensors"), strict=True)
    return model.eval(), meta
