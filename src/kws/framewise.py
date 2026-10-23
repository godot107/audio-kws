"""Phase 6: a truly streaming GRU that reads one 10 ms frame at a time and answers after every frame.

The windowed models re-read a whole second every 0.1 s (101 frames per decision). This one is unidirectional and
carries its state forward, so each new frame costs one GRU step: about 10 times less work per decision, and it
can answer the moment a word ends.

Training: 2 s sequences cut from [1 s silence | clip | 1 s silence] (the same canvas as stream-aware training),
with the word fully inside or absent. Frame targets are "none" everywhere except the TARGET_S right after the word
ends, which carry the word. Training noise as in phase 2, and (like phase 5) a share of sequences are LibriSpeech
pieces labelled "none" throughout. The posterior every 10th frame feeds the same detector as the windowed models.

Over a stream, the GRU runs on overlapping segments in parallel: each segment starts WARMUP_S early from a zero state,
and the warm-up output is discarded.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from . import config, data, features, models, stream, tracking, train as tr

SEQ_S = 2.0
TARGET_S = 0.25
WARMUP_S = 2.0
SEGMENT_S = 120.0
HP = {"epochs": 30, "batch_size": 128, "lr": 3e-3, "weight_decay": 1e-2, "hidden": 160, "layers": 2,
      "time_mask": 20, "freq_mask": 8, "noise_p": 0.8, "noise_snr_db": [0.0, 20.0], "neg_p": 0.25, "absent_p": 0.15}


class FrameGRU(nn.Module):
    def __init__(self, hidden=160, layers=2, dropout=0.2, n_mels=config.N_MELS, n_classes=len(config.WORDS) + 1):
        super().__init__()
        self.norm = models._Norm(n_mels)
        self.rnn = nn.GRU(n_mels, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x, h=None):              # x: (B, M, T) -> logits (B, T, C), state
        out, h = self.rnn(self.norm(x).transpose(1, 2), h)
        return self.head(out), h


def vocab() -> list:
    return list(config.WORDS) + [tr.NONE_NAME]


def _batch_maker(waves, ytr, hp, gen, dev):
    """Returns make(idx) -> (log-mel (B, 40, T), frame labels (B, T))."""
    noises = [torch.from_numpy(data.noises()[k]).to(dev) for k in data.TRAIN_NOISES]
    neg = features.load_negatives()
    extent = torch.from_numpy(tr.word_extent(waves))
    none = len(config.WORDS)
    n = config.CLIP
    seq = int(SEQ_S * config.SR)
    n_frames = seq // config.HOP + 1
    tgt = int(TARGET_S * config.SR) // config.HOP

    def make(idx):
        b = len(idx)
        wb = torch.from_numpy(waves[idx].astype(np.float32) / 32768).to(dev)
        ps = wb.pow(2).mean(1) + 1e-10
        canvas = torch.zeros(b, 3 * n, device=dev)
        canvas[:, n:2 * n] = wb
        on, off = extent[idx, 0].to(dev).float(), extent[idx, 1].to(dev).float()
        # sequence start s in canvas samples: word inside needs s <= n + on and s + seq >= n + off + target
        lo = (n + off + TARGET_S * config.SR - seq).clamp(min=0)
        hi = (n + on).clamp(max=3 * n - seq)
        u = torch.rand(b, generator=gen).to(dev)
        start = (lo + u * (hi - lo).clamp(min=0)).long()
        absent = torch.rand(b, generator=gen).to(dev) < hp["absent_p"]          # word cut out entirely
        start = torch.where(absent, torch.zeros_like(start), start)             # [0, seq) is all silence...
        cut = canvas.gather(1, start[:, None] + torch.arange(seq, device=dev)[None, :])
        cut = torch.where(absent[:, None], torch.zeros_like(cut), cut)
        labels = torch.full((b, n_frames), none, dtype=torch.long)
        end_f = ((n + off - start.float()) / config.HOP).long().cpu()
        word = torch.from_numpy(np.asarray(ytr[idx], dtype=np.int64))
        frames = torch.arange(n_frames)[None, :]
        is_word = (frames >= end_f[:, None]) & (frames < end_f[:, None] + tgt) & ~absent.cpu()[:, None]
        labels = torch.where(is_word, word[:, None].expand(-1, n_frames), labels)
        swap = (torch.rand(b, generator=gen) < hp["neg_p"]).numpy()             # LibriSpeech speech, all "none"
        if swap.any():
            k = int(swap.sum())
            pick = np.sort(torch.randint(0, len(neg), (2 * k,), generator=gen).numpy())
            nb = torch.from_numpy(neg[pick].astype(np.float32) / 32768).to(dev).reshape(k, 2 * n)[:, :seq]
            sw = torch.from_numpy(swap).to(dev)
            nb = nb * torch.sqrt(ps[sw][:, None] / (nb.pow(2).mean(1, keepdim=True) + 1e-10))
            cut[sw] = nb
            labels[torch.from_numpy(swap)] = none
        which = torch.randint(0, len(noises), (b,), generator=gen)
        bed = torch.empty_like(cut)
        for i in range(b):
            nz = noises[int(which[i])]
            s0 = int(torch.randint(0, len(nz) - seq, (1,), generator=gen))
            bed[i] = nz[s0:s0 + seq]
        lo_db, hi_db = hp["noise_snr_db"]
        snr = lo_db + (hi_db - lo_db) * torch.rand(b, generator=gen)
        use = (torch.rand(b, generator=gen) < hp["noise_p"]).float()
        gain = torch.sqrt(ps / ((bed.pow(2).mean(1) + 1e-10) * 10 ** (snr.to(dev) / 10))) * use.to(dev)
        mel = features.logmel_torch(cut + bed * gain[:, None])
        return _mask(mel, hp, gen), labels.to(dev)
    return make


def _mask(x, hp, gen):
    """One time mask and one frequency mask per sequence (no shift: the targets are tied to frame positions)."""
    b, m, t = x.shape
    dev = x.device
    floor = x.amin(dim=(1, 2), keepdim=True)
    tw = torch.randint(0, hp["time_mask"] + 1, (b,), generator=gen)
    t0 = (torch.rand(b, generator=gen) * (t - tw)).long()
    fw = torch.randint(0, hp["freq_mask"] + 1, (b,), generator=gen)
    f0 = (torch.rand(b, generator=gen) * (m - fw)).long()
    tt, ff = torch.arange(t)[None, :], torch.arange(m)[None, :]
    tmask = ((tt >= t0[:, None]) & (tt < (t0 + tw)[:, None])).to(dev)
    fmask = ((ff >= f0[:, None]) & (ff < (f0 + fw)[:, None])).to(dev)
    return torch.where(tmask[:, None, :] | fmask[:, :, None], floor, x)


def train(run: str, seed=config.SEED, require_cuda=False, limit=None, **overrides):
    hp = {**HP, **overrides, "seed": seed, "noise": list(data.TRAIN_NOISES), "negatives": True,
          "vocab": vocab(), "seq_s": SEQ_S, "target_s": TARGET_S}
    tr.seed_all(seed)
    dev = tr.device(require_cuda)
    xtr, ytr = features.load_cache("official-train")
    waves = features.load_wave_cache("official-train")
    if limit:
        sel = np.sort(np.random.default_rng(config.SEED).choice(len(ytr), limit, replace=False))
        xtr, ytr, waves = xtr[sel], ytr[sel], waves[sel]
    waves, ytr = np.asarray(waves), np.asarray(ytr)
    model = FrameGRU(hp["hidden"], hp["layers"])
    tr.fit_norm(model, np.asarray(xtr))
    model.to(dev)
    gen = torch.Generator().manual_seed(seed)
    make = _batch_maker(waves, ytr, hp, gen, dev)
    vgen = torch.Generator().manual_seed(seed + 1000)
    xva, yva = features.load_cache("official-val")
    vwaves = np.asarray(_val_waves())
    vmake = _batch_maker(vwaves, yva, {**hp, "time_mask": 0, "freq_mask": 0}, vgen, dev)
    vbatches = [vmake(np.arange(i, min(i + 256, len(yva)))) for i in range(0, min(len(yva), 4096), 256)]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    steps = hp["epochs"] * int(np.ceil(len(ytr) / hp["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state, history = np.inf, None, []
    t_start = time.time()
    with tracking.run(run, {"arch": "framegru", "split": "official", "device": dev.type, "seed": seed}) as trk:
        trk.params({k: v for k, v in hp.items() if k != "vocab"})
        for epoch in range(hp["epochs"]):
            model.train()
            order = torch.randperm(len(ytr), generator=gen).numpy()
            tot, cnt = 0.0, 0
            for i in range(0, len(order), hp["batch_size"]):
                idx = np.sort(order[i:i + hp["batch_size"]])
                xb, yb = make(idx)
                logits, _ = model(xb)
                loss = loss_fn(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                tot, cnt = tot + loss.item() * len(idx), cnt + len(idx)
            model.eval()
            with torch.no_grad():
                vl = np.mean([float(loss_fn(model(xb)[0].reshape(-1, len(config.WORDS) + 1), yb.reshape(-1)))
                              for xb, yb in vbatches])
            vl = float(vl)
            history.append({"epoch": epoch + 1, "train_loss": tot / cnt, "val_loss": vl})
            trk.metrics({"train_loss": tot / cnt, "val_loss": vl, "lr": sched.get_last_lr()[0]}, step=epoch + 1)
            print(f"[{run}] epoch {epoch + 1:2d}  train {tot / cnt:.3f}  val {vl:.3f}  ({time.time() - t_start:.0f}s)", flush=True)
            if vl < best - 1e-4:
                best = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        trk.metrics({"best_val_loss": best, "train_seconds": time.time() - t_start})
    model.load_state_dict(best_state)
    meta = {"run": run, "arch": "framegru", "split": "official", "hp": hp, "params": models.n_params(model),
            "device": dev.type, "train_seconds": time.time() - t_start, "history": history}
    tr.save(model.cpu(), meta)
    return model, meta


def _val_waves():
    """Validation clips as int16 waveforms (read once from the wav files; small, ~10k clips)."""
    import pandas as pd
    df = pd.read_csv(config.FEATURES / "index.csv")
    sel = df[df["split"] == "val"]
    _, y = features.load_cache("official-val")
    assert (sel["label"].to_numpy() == y).all()
    return np.stack([np.clip(data.load_wav(p) * 32767, -32768, 32767).astype(np.int16) for p in sel["path"]])


def load(run: str):
    from safetensors.torch import load_file
    d = config.MODELS / run
    meta = json.loads((d / "config.json").read_text())
    model = FrameGRU(meta["hp"]["hidden"], meta["hp"]["layers"])
    model.load_state_dict(load_file(d / "model.safetensors"), strict=True)
    return model.eval(), meta


@torch.no_grad()
def stream_posteriors(model, wave: np.ndarray, dev) -> np.ndarray:
    """Softmax every 10th frame (every 0.1 s, at the frame's own time) over a whole stream. Segments of SEGMENT_S run
    in parallel, each starting WARMUP_S early from a zero state; the warm-up output is dropped."""
    w = torch.from_numpy(wave.astype(np.float32)).to(dev)
    chunk = 600 * config.SR
    mel = torch.cat([features.logmel_torch(w[i:i + chunk + config.N_FFT])[:, :chunk // config.HOP]
                     for i in range(0, len(w), chunk)], dim=1)                       # (40, T)
    t = mel.shape[1]
    seg, warm = int(SEGMENT_S * 100), int(WARMUP_S * 100)
    starts = list(range(0, t, seg))
    pieces = []
    for s0 in starts:
        a = max(0, s0 - warm)
        x = mel[:, a:min(t, s0 + seg)]
        pieces.append((x, s0 - a))
    longest = max(p[0].shape[1] for p in pieces)
    floor = mel.min()
    batch = torch.full((len(pieces), config.N_MELS, longest), float(floor), device=dev)
    for i, (x, _) in enumerate(pieces):
        batch[i, :, :x.shape[1]] = x
    model.eval()
    out = []
    for i in range(0, len(pieces), 16):
        out.append(torch.softmax(model(batch[i:i + 16])[0].float(), -1))
    probs = torch.cat(out)                                                               # (S, longest, C)
    full = torch.cat([probs[i, skip:skip + min(seg, t - s0)] for i, ((x, skip), s0) in enumerate(zip(pieces, starts))])
    step = int(stream.HOP_S * 100)
    return full[step - 1::step].cpu().numpy()            # posterior at 0.1 s, 0.2 s, ...


def run_streams(runs: list[str], kind="words"):
    """Same scoring as stream.run, but with stream_posteriors. Decision i is at time (i + 1) * 0.1 s."""
    dev = tr.device()
    models_ = {r: load(r)[0].to(dev) for r in runs}
    v = vocab()
    cmd_idx = np.array([v.index(c) for c in stream.COMMANDS])
    res = {r: {} for r in runs}
    prefix, make = stream.KINDS[kind]
    for noise_name, cond, wave, ev in make():
        hours = len(wave) / config.SR / 3600
        print(f"{noise_name}/{cond}: {hours:.2f} h", flush=True)
        for r, m in models_.items():
            post = stream.smooth(stream_posteriors(m, wave, dev))
            res[r].setdefault(cond, {})[noise_name] = {
                "hours": hours,
                "by_threshold": {str(th): stream.score(stream.detect(post, th, cmd_idx, v, t0=stream.HOP_S), ev)
                                 for th in stream.THRESHOLDS}}
    for r in runs:
        payload = {"system": r, "commands": list(stream.COMMANDS), "hop_s": stream.HOP_S, "smooth": stream.SMOOTH,
                   "refractory_s": stream.REFRACTORY_S, "conditions": stream.CONDITIONS, "results": res[r]}
        (config.RESULTS / f"{prefix}-{r}.json").write_text(json.dumps(payload, indent=1))
    return res
