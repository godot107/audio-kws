"""Streaming test: how often does an always-listening model fire by mistake?

The clip test hands each model one centred word at a time. A device instead hears a continuous stream,
so a 1 s window slides along it every 100 ms and the model must decide when a command was said. Here:

- **Streams:** every test clip (unseen speakers), shuffled and split into three parts. Each part is laid
  end to end with 0.5-2 s pauses over a bed of one held-out noise (cat, tap, pink), looped. Two
  levels: quiet (speech 20 dB above the bed) and noisy (5 dB).
- **Commands:** the 10 standard ones (yes, no, up, down, left, right, on, off, stop, go). The other 25 words
  are things the device should ignore.
- **Detector:** softmax per window, averaged over the last 3 windows (300 ms). Fire a command when its
  averaged probability reaches the threshold, then stay silent for 1 s.
- **Scoring:** a detection is a *hit* if it names a command being said, while it is said or up to 1 s
  after. Anything else is a *false alarm*, split by where it happened: during another word, during the
  pauses (noise only), or a wrong command during a command. False alarms per hour of stream, and the
  share of commands caught, for a sweep of thresholds.

Caveat: all 35 words were in training, so "other words" here are words the model knows. The
out-of-vocabulary streams (`kind="oov"`) fix that: LibriSpeech read speech (dev-clean + test-clean), only
sentences with no command and no sound-alike (know, write, rite...), laid out the same way at the same speech
level. Every firing there is a false alarm.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from . import config, data, evaluate, features

COMMANDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
HOP_S = 0.1                       # window step
SMOOTH = 3                        # windows averaged (causal)
REFRACTORY_S = 1.0
LATE_S = 1.0                      # a hit may land up to this long after the word ends
GAP_S = (0.5, 2.0)
CONDITIONS = {"quiet": 20, "noisy": 5}
THRESHOLDS = np.round(1 - np.logspace(np.log10(0.8), -4, 31), 6)   # 0.2 ... 0.9999


def build_stream(paths, words, noise: np.ndarray, rng):
    """Lay the clips end to end with random pauses over a looped noise bed. Returns the speech, the bed scaled
    to the clips' mean power (0 dB; scale it down for other SNRs) and an events table (word, start_s, end_s)."""
    pieces, events, t = [], [], 0
    for p, w in zip(paths, words):
        gap = int(rng.uniform(*GAP_S) * config.SR)
        x, sr = sf.read(config.RAW / p, dtype="float32")
        assert sr == config.SR
        pieces += [np.zeros(gap, np.float32), x]
        events.append((w, (t + gap) / config.SR, (t + gap + len(x)) / config.SR))
        t += gap + len(x)
    ps = float(np.mean(np.concatenate(pieces[1::2]) ** 2))
    pieces.append(np.zeros(int(GAP_S[1] * config.SR), np.float32))
    speech = np.concatenate(pieces)
    reps = int(np.ceil(len(speech) / len(noise))) + 1
    start = int(rng.integers(0, len(noise)))
    bed = np.tile(noise, reps)[start:start + len(speech)]
    bed = (bed * np.sqrt(ps / float(np.mean(noise ** 2)))).astype(np.float32)
    return speech, bed, pd.DataFrame(events, columns=["word", "start", "end"])


def mix(speech: np.ndarray, bed: np.ndarray, snr_db: float) -> np.ndarray:
    return (speech + bed * np.float32(10 ** (-snr_db / 20))).astype(np.float32)


@torch.no_grad()
def window_posteriors(model, wave: np.ndarray, dev, batch=1024) -> np.ndarray:
    """Softmax for a 1 s window every 100 ms. The log-mel is computed once over the whole stream and
    sliced, so a window's edge frames see the real neighbouring audio (as a device would)."""
    w = torch.from_numpy(wave.astype(np.float32)).to(dev)
    chunk = 600 * config.SR                                   # 10 min at a time, frames aligned to the hop
    mel = torch.cat([features.logmel_torch(w[i:i + chunk + config.N_FFT])[:, :chunk // config.HOP]
                     for i in range(0, len(w), chunk)], dim=1)
    step = int(HOP_S * config.SR) // config.HOP               # 10 frames
    wins = mel.unfold(1, config.N_FRAMES, step).permute(1, 0, 2)   # (n_windows, 40, 101)
    model.eval()
    out = [torch.softmax(model(wins[i:i + batch].contiguous()).float(), 1).cpu()
           for i in range(0, len(wins), batch)]
    return torch.cat(out).numpy()


def smooth(post: np.ndarray, k=SMOOTH) -> np.ndarray:
    c = np.cumsum(np.vstack([np.zeros((1, post.shape[1])), post]), axis=0)
    idx = np.arange(1, len(post) + 1)
    lo = np.maximum(idx - k, 0)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


def detect(post: np.ndarray, threshold: float, cmd_idx) -> list[tuple[float, int]]:
    """(time_s, label) of each firing; time = end of the window that fired."""
    sub = post[:, cmd_idx]
    best = sub.argmax(1)
    cand = np.flatnonzero(sub[np.arange(len(sub)), best] >= threshold)
    out, quiet_until = [], -1.0
    for i in cand:
        t = i * HOP_S + 1.0
        if t >= quiet_until:
            out.append((t, int(cmd_idx[best[i]])))
            quiet_until = t + REFRACTORY_S
    return out


def score(dets, events: pd.DataFrame) -> dict:
    """Match detections to command utterances; classify every other detection as a false alarm."""
    starts, ends = events["start"].to_numpy(), events["end"].to_numpy()
    labels = events["word"].map(config.LABEL).fillna(-1).astype(int).to_numpy()
    is_cmd = events["word"].isin(COMMANDS).to_numpy()
    hit = np.zeros(len(events), bool)
    fa = {"other_word": 0, "pause": 0, "wrong_command": 0}
    for t, lab in dets:
        # utterances this detection could belong to: started before t, ended less than LATE_S before t
        cand = np.flatnonzero((starts < t) & (ends + LATE_S > t))
        match = [j for j in cand if is_cmd[j] and labels[j] == lab]
        if match:
            hit[match[0]] = True            # a repeat on an already-caught word is not a false alarm
            continue
        if any(is_cmd[j] for j in cand):
            fa["wrong_command"] += 1
        elif len(cand):
            fa["other_word"] += 1
        else:
            fa["pause"] += 1
    return {"commands": int(is_cmd.sum()), "hits": int(hit[is_cmd].sum()), **fa}


# Commands and words that sound the same; a LibriSpeech sentence containing any of them is left out.
OOV_BAN = {"YES", "NO", "KNOW", "UP", "DOWN", "LEFT", "RIGHT", "WRITE", "WRIGHT", "RITE", "ON", "OFF", "STOP", "GO"}


def oov_utterances() -> list:
    out = []
    for t in sorted((config.LIBRI / "LibriSpeech").glob("*/*/*/*.trans.txt")):
        for line in t.read_text().splitlines():
            uid, *words = line.split()
            if not any(w.split("'")[0] in OOV_BAN for w in words):
                out.append(t.parent / f"{uid}.flac")
    return out


def speech_power(n=2000, seed=config.SEED) -> float:
    """Mean power of Speech Commands test clips (as read, with their own pauses): the level OOV speech is set to."""
    df = evaluate.test_index("official")
    idx = np.random.default_rng(seed).choice(len(df), n, replace=False)
    return float(np.mean([np.mean(sf.read(config.RAW / p, dtype="float32")[0] ** 2) for p in df["path"].iloc[idx]]))


def oov_streams(seed=config.SEED):
    """Same layout as streams(), with LibriSpeech sentences instead of clips, each scaled to the clips' mean power,
    over the same held-out noise beds at the same levels."""
    utts = oov_utterances()
    ps = speech_power()
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(len(utts)), len(data.HELDOUT_NOISES))
    nz = data.noises()
    for k, (noise_name, part) in enumerate(zip(data.HELDOUT_NOISES, parts)):
        r = np.random.default_rng([seed, k, 1])
        pieces, events, t = [], [], 0
        for i in part:
            x, sr = sf.read(utts[i], dtype="float32")
            assert sr == config.SR
            x = x * np.float32(np.sqrt(ps / (np.mean(x ** 2) + 1e-10)))
            gap = int(r.uniform(*GAP_S) * config.SR)
            pieces += [np.zeros(gap, np.float32), x]
            events.append(("_oov_", (t + gap) / config.SR, (t + gap + len(x)) / config.SR))
            t += gap + len(x)
        pieces.append(np.zeros(int(GAP_S[1] * config.SR), np.float32))
        speech = np.concatenate(pieces)
        noise = nz[noise_name]
        reps = int(np.ceil(len(speech) / len(noise))) + 1
        start = int(r.integers(0, len(noise)))
        bed = (np.tile(noise, reps)[start:start + len(speech)] * np.sqrt(ps / float(np.mean(noise ** 2)))).astype(np.float32)
        ev = pd.DataFrame(events, columns=["word", "start", "end"])
        for cond, snr in CONDITIONS.items():
            yield noise_name, cond, mix(speech, bed, snr), ev


def streams(seed=config.SEED):
    """The fixed set of streams: (noise, condition, wave, events). Same for every model."""
    df = evaluate.test_index("official")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    parts = np.array_split(order, len(data.HELDOUT_NOISES))
    nz = data.noises()
    for k, (noise_name, part) in enumerate(zip(data.HELDOUT_NOISES, parts)):
        sub = df.iloc[np.sort(part)].sample(frac=1, random_state=seed)
        speech, bed, ev = build_stream(sub["path"], sub["word"], nz[noise_name], np.random.default_rng([seed, k]))
        for cond, snr in CONDITIONS.items():      # same words and pauses at both levels; only the bed changes
            yield noise_name, cond, mix(speech, bed, snr), ev


def run(runs: list[str], limit_s: float | None = None, kind: str = "words"):
    """Score every run on the same streams; write results/stream-<run>.json (kind="words": the Speech Commands
    test clips) or results/oov-<run>.json (kind="oov": LibriSpeech sentences without commands)."""
    from . import train as tr
    dev = tr.device()
    cmd_idx = np.array([config.LABEL[c] for c in COMMANDS])
    models_ = {r: tr.load(r)[0].to(dev) for r in runs}
    res = {r: {} for r in runs}
    for noise_name, cond, wave, ev in (streams() if kind == "words" else oov_streams()):
        if limit_s:
            wave, ev = wave[:int(limit_s * config.SR)], ev[ev["end"] < limit_s - 1]
        hours = len(wave) / config.SR / 3600
        print(f"{noise_name}/{cond}: {hours:.2f} h, {ev['word'].isin(COMMANDS).sum()} commands", flush=True)
        for r, m in models_.items():
            post = smooth(window_posteriors(m, wave, dev))
            res[r].setdefault(cond, {})[noise_name] = {
                "hours": hours, "by_threshold": {str(th): score(detect(post, th, cmd_idx), ev) for th in THRESHOLDS}}
    for r in runs:
        payload = {"system": r, "commands": list(COMMANDS), "hop_s": HOP_S, "smooth": SMOOTH,
                   "refractory_s": REFRACTORY_S, "conditions": CONDITIONS, "results": res[r]}
        prefix = "stream" if kind == "words" else "oov"
        (config.RESULTS / f"{prefix}-{r}{'-limit' if limit_s else ''}.json").write_text(json.dumps(payload, indent=1))
    return res


def curve(payload: dict, cond: str) -> pd.DataFrame:
    """Pool the three noise streams of one condition: per threshold, hit rate and false alarms per hour."""
    rows = []
    for th in THRESHOLDS:
        tot = {"hours": 0.0, "commands": 0, "hits": 0, "other_word": 0, "pause": 0, "wrong_command": 0}
        for s in payload["results"][cond].values():
            r = s["by_threshold"][str(th)]
            tot["hours"] += s["hours"]
            for k in tot:
                if k != "hours":
                    tot[k] += r[k]
        fa = tot["other_word"] + tot["pause"] + tot["wrong_command"]
        rows.append({"threshold": th, "hit_rate": tot["hits"] / tot["commands"] if tot["commands"] else float("nan"), "fa_per_hour": fa / tot["hours"],
                     **{f"fa_{k}_per_hour": tot[k] / tot["hours"] for k in ("other_word", "pause", "wrong_command")}})
    return pd.DataFrame(rows)


def at_budget(c: pd.DataFrame, fa_per_hour: float) -> dict:
    """Best hit rate among thresholds whose false-alarm rate is within the budget."""
    ok = c[c["fa_per_hour"] <= fa_per_hour]
    if not len(ok):
        return {"hit_rate": 0.0, "threshold": None}
    best = ok.loc[ok["hit_rate"].idxmax()]
    return {"hit_rate": float(best["hit_rate"]), "threshold": float(best["threshold"])}


BUDGETS = (1, 10)                 # false alarms per hour


def _md_table(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def summary_table(seeds=(42, 43, 44)) -> pd.DataFrame:
    """Share of commands caught within each false-alarm budget, mean over seeds, plus both at the loosest
    threshold (0.2)."""
    rows = []
    for arch in ("gru", "lstm", "cnn"):
        for training, suffix in (("clean", ""), ("noise", "-noise"), ("stream-aware", "-stream")):
            runs = [f"{arch}-official{suffix}" + ("" if s == 42 else f"-s{s}") for s in seeds]
            paths = [config.RESULTS / f"stream-{r}.json" for r in runs]
            if not all(p.exists() for p in paths):
                continue
            ps = [json.loads(p.read_text()) for p in paths]
            row = {"model": arch, "training": training}
            for cond in CONDITIONS:
                cs = [curve(p, cond) for p in ps]
                for b in BUDGETS:
                    row[f"{cond}: caught at <= {b} FA/h"] = np.mean([at_budget(c, b)["hit_rate"] for c in cs])
                row[f"{cond}: caught at 0.2"] = np.mean([c.hit_rate.iloc[0] for c in cs])
                row[f"{cond}: FA/h at 0.2"] = np.mean([c.fa_per_hour.iloc[0] for c in cs])
            rows.append(row)
    return pd.DataFrame(rows)


def report(seeds=(42, 43, 44)) -> str:
    """results/stream_summary.md from summary_table()."""
    md = ("# Streaming: commands caught vs false alarms per hour\n\n"
          f"10 commands, 1 s window every {HOP_S} s, {SMOOTH}-window average, {REFRACTORY_S} s refractory. "
          "Test speakers over held-out noise (cat, tap, pink), quiet = 20 dB, noisy = 5 dB. Mean of seeds "
          f"{', '.join(map(str, seeds))}.\n\n" + _md_table(summary_table(seeds)) + "\n")
    oov = oov_table(seeds)
    if len(oov):
        md += ("\n## Unfamiliar speech (LibriSpeech sentences without commands)\n\n"
               "False alarms per hour on 7.2 h of read speech the models never trained on, and commands caught when the "
               "threshold must keep that under 10 an hour.\n\n" + _md_table(oov) + "\n")
    (config.RESULTS / "stream_summary.md").write_text(md)
    return md


def oov_table(seeds=(42, 43, 44), budget=10) -> pd.DataFrame:
    """Out-of-vocabulary check, mean over seeds, per condition:
    - the false-alarm rate on LibriSpeech at the threshold that held the known-word stream to `budget`;
    - the share of commands caught when the threshold is instead set so LibriSpeech stays within `budget`."""
    rows = []
    for arch in ("gru", "lstm", "cnn"):
        for training, suffix in (("clean", ""), ("noise", "-noise"), ("stream-aware", "-stream")):
            runs = [f"{arch}-official{suffix}" + ("" if s == 42 else f"-s{s}") for s in seeds]
            paths = [(config.RESULTS / f"stream-{r}.json", config.RESULTS / f"oov-{r}.json") for r in runs]
            if not all(a.exists() and b.exists() for a, b in paths):
                continue
            row = {"model": arch, "training": training}
            for cond in CONDITIONS:
                fa_oov, caught = [], []
                for a, b in paths:
                    words, oov = curve(json.loads(a.read_text()), cond), curve(json.loads(b.read_text()), cond)
                    th = at_budget(words, budget)["threshold"]
                    fa_oov.append(float(oov.loc[oov.threshold == th, "fa_per_hour"].iloc[0]) if th is not None else np.nan)
                    ok = oov[oov.fa_per_hour <= budget]
                    th2 = ok.threshold.min() if len(ok) else None      # the loosest threshold within budget
                    caught.append(float(words.loc[words.threshold == th2, "hit_rate"].iloc[0]) if th2 is not None else 0.0)
                row[f"{cond}: unfamiliar-speech FA/h at the known-word {budget}/h setting"] = np.mean(fa_oov)
                row[f"{cond}: caught with unfamiliar speech held to {budget}/h"] = np.mean(caught)
            rows.append(row)
    return pd.DataFrame(rows)
