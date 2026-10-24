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
def window_posteriors(model, wave: np.ndarray, dev, batch=256) -> np.ndarray:   # 1024 OOMed with other GPU apps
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


def detect(post: np.ndarray, threshold: float, cmd_idx, vocab=config.WORDS, t0=1.0) -> list[tuple[float, str]]:
    """(time_s, word) of each firing; time = end of the window that fired. cmd_idx: the commands' positions in
    the model's output (`vocab`)."""
    sub = post[:, cmd_idx]
    best = sub.argmax(1)
    cand = np.flatnonzero(sub[np.arange(len(sub)), best] >= threshold)
    out, quiet_until = [], -1.0
    for i in cand:
        t = i * HOP_S + t0                    # windowed models: decision i ends at i * 0.1 + 1 s
        if t >= quiet_until:
            out.append((t, vocab[int(cmd_idx[best[i]])]))
            quiet_until = t + REFRACTORY_S
    return out


def score(dets, events: pd.DataFrame) -> dict:
    """Match detections to command utterances; classify every other detection as a false alarm."""
    starts, ends = events["start"].to_numpy(), events["end"].to_numpy()
    words = events["word"].to_numpy()
    is_cmd = events["word"].isin(COMMANDS).to_numpy()
    hit = np.zeros(len(events), bool)
    fa = {"other_word": 0, "pause": 0, "wrong_command": 0}
    for t, said in dets:
        # utterances this detection could belong to: started before t, ended less than LATE_S before t
        cand = np.flatnonzero((starts < t) & (ends + LATE_S > t))
        match = [j for j in cand if is_cmd[j] and words[j] == said]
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


def oov_utterances(root=None) -> list:
    """LibriSpeech sentences without commands or sound-alikes. Default: the test subsets (dev-clean, test-clean) only;
    train-clean-100, if present, is for training negatives and must never leak into the test."""
    roots = [root] if root else [config.LIBRI / "LibriSpeech" / name for name in config.LIBRI_SUBSETS]
    out = []
    for t in sorted(p for r in roots for p in r.glob("*/*/*.trans.txt")):
        for line in t.read_text().splitlines():
            uid, *words = line.split()
            if not any(w.split("'")[0] in OOV_BAN for w in words):
                out.append(t.parent / f"{uid}.flac")
    return out


AMI_MARGIN_S = 0.5      # cut this much around every banned or cut-off word (forced-alignment times are approximate)
AMI_MERGE_S = 0.5       # words closer than this belong to one stretch of speech
AMI_MIN_S, AMI_MAX_S = 1.0, 20.0


def ami_segments() -> list:
    """Stretches of AMI meeting speech (headset mix, all speakers) with no command, sound-alike or cut-off word within
    AMI_MARGIN_S: [(wav path, start_s, end_s)], 1-20 s each. Laughter, coughs and "yeah" stay in, as in a real room."""
    import zipfile
    from defusedxml import ElementTree
    out = []
    with zipfile.ZipFile(config.AMI / config.AMI_ANNOT_URL.rsplit("/", 1)[1]) as z:
        names = z.namelist()
        for m in config.AMI_MEETINGS:
            words, bad = [], []
            for n in sorted(x for x in names if x.startswith(f"words/{m}.") and x.endswith(".words.xml")):
                for el in ElementTree.fromstring(z.read(n)):
                    if not el.tag.endswith("w") or el.get("punc") == "true" or el.get("starttime") is None:
                        continue
                    a, b = float(el.get("starttime")), float(el.get("endtime"))
                    words.append((a, b))
                    tok = (el.text or "").upper().split("'")[0]
                    if tok in OOV_BAN or el.get("trunc") == "true":
                        bad.append((a - AMI_MARGIN_S, b + AMI_MARGIN_S))
            words.sort()
            stretches = []
            for a, b in words:
                if stretches and a - stretches[-1][1] < AMI_MERGE_S:
                    stretches[-1][1] = max(stretches[-1][1], b)
                else:
                    stretches.append([a, b])
            bad.sort()
            for a, b in stretches:
                pieces = [(a, b)]
                for ba, bb in bad:
                    if bb <= a or ba >= b:
                        continue
                    pieces = [q for pa, pb in pieces for q in ((pa, min(pb, ba)), (max(pa, bb), pb)) if q[1] - q[0] > 0]
                for pa, pb in pieces:
                    while pb - pa >= AMI_MIN_S:
                        e = min(pb, pa + AMI_MAX_S)
                        out.append((config.AMI / f"{m}.Mix-Headset.wav", round(pa, 3), round(e, 3)))
                        pa = e
    return out


def meeting_streams(seed=config.SEED):
    return speech_streams(ami_segments(), seed)


def speech_power(n=2000, seed=config.SEED) -> float:
    """Mean power of Speech Commands test clips (as read, with their own pauses): the level OOV speech is set to."""
    df = evaluate.test_index("official")
    idx = np.random.default_rng(seed).choice(len(df), n, replace=False)
    return float(np.mean([np.mean(sf.read(config.RAW / p, dtype="float32")[0] ** 2) for p in df["path"].iloc[idx]]))


def oov_streams(seed=config.SEED):
    """Same layout as streams(), with LibriSpeech sentences instead of clips, each scaled to the clips' mean power,
    over the same held-out noise beds at the same levels."""
    return speech_streams(oov_utterances(), seed)


def _read_item(item) -> np.ndarray:
    """A path (whole file) or (path, start_s, end_s)."""
    if isinstance(item, tuple):
        path, a, b = item
        x, sr = sf.read(path, dtype="float32", start=int(a * config.SR), stop=int(b * config.SR))
    else:
        x, sr = sf.read(item, dtype="float32")
    assert sr == config.SR
    return x


def speech_streams(utts: list, seed=config.SEED):
    """Negative-only streams from speech items (see _read_item), laid out like the LibriSpeech stream."""
    ps = speech_power()
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(len(utts)), len(data.HELDOUT_NOISES))
    nz = data.noises()
    for k, (noise_name, part) in enumerate(zip(data.HELDOUT_NOISES, parts)):
        r = np.random.default_rng([seed, k, 1])
        pieces, events, t = [], [], 0
        for i in part:
            x = _read_item(utts[i])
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


def streams(seed=config.SEED, words=None):
    """The fixed set of streams: (noise, condition, wave, events). Same for every model. words: only these
    test words (phase 4 splits the stream into known and held-out words)."""
    df = evaluate.test_index("official")
    if words is not None:
        df = df[df["word"].isin(words)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    parts = np.array_split(order, len(data.HELDOUT_NOISES))
    nz = data.noises()
    for k, (noise_name, part) in enumerate(zip(data.HELDOUT_NOISES, parts)):
        sub = df.iloc[np.sort(part)].sample(frac=1, random_state=seed)
        speech, bed, ev = build_stream(sub["path"], sub["word"], nz[noise_name], np.random.default_rng([seed, k]))
        for cond, snr in CONDITIONS.items():      # same words and pauses at both levels; only the bed changes
            yield noise_name, cond, mix(speech, bed, snr), ev


KINDS = {  # kind -> (results prefix, stream maker)
    "words": ("stream", lambda: streams()),
    "oov": ("oov", lambda: oov_streams()),
    "known-ho": ("hoknown", lambda: streams(words=[w for w in config.WORDS if w not in data.HOLDOUT_WORDS])),
    "unknown-ho": ("hounknown", lambda: streams(words=list(data.HOLDOUT_WORDS))),
    "meetings": ("ami", lambda: meeting_streams()),
}


def run(runs: list[str], limit_s: float | None = None, kind: str = "words"):
    """Score every run on the same streams; write results/<prefix>-<run>.json. Kinds: "words" (all Speech Commands
    test clips), "oov" (LibriSpeech sentences without commands), "known-ho" / "unknown-ho" (test clips of the words
    the phase-4 models trained on / never heard)."""
    from . import train as tr
    dev = tr.device()
    models_, vocabs = {}, {}
    for r in runs:
        m, meta = tr.load(r)
        models_[r], vocabs[r] = m.to(dev), tr.vocab(meta)
    res = {r: {} for r in runs}
    prefix, make = KINDS[kind]
    for noise_name, cond, wave, ev in make():
        if limit_s:
            wave, ev = wave[:int(limit_s * config.SR)], ev[ev["end"] < limit_s - 1]
        hours = len(wave) / config.SR / 3600
        print(f"{noise_name}/{cond}: {hours:.2f} h, {ev['word'].isin(COMMANDS).sum()} commands", flush=True)
        for r, m in models_.items():
            post = smooth(window_posteriors(m, wave, dev))
            cmd_idx = np.array([vocabs[r].index(c) for c in COMMANDS])
            res[r].setdefault(cond, {})[noise_name] = {
                "hours": hours,
                "by_threshold": {str(th): score(detect(post, th, cmd_idx, vocabs[r]), ev) for th in THRESHOLDS}}
    for r in runs:
        payload = {"system": r, "commands": list(COMMANDS), "hop_s": HOP_S, "smooth": SMOOTH,
                   "refractory_s": REFRACTORY_S, "conditions": CONDITIONS, "results": res[r]}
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


SYSTEMS = [(arch, training, f"{arch}-official{suffix}")
           for arch in ("gru", "lstm", "cnn")
           for training, suffix in (("clean", ""), ("noise", "-noise"), ("stream-aware", "-stream"),
                                    ("noise + LibriSpeech negatives", "-neg"))] + \
          [("framegru", "v1: one word per 2 s sequence", "framegru-official"),
           ("framegru", "v2: 3 items per 6 s sequence", "framegru2-official")]


def _runs(base: str, seeds) -> list[str]:
    return [base + ("" if s == 42 else f"-s{s}") for s in seeds]


def summary_table(seeds=(42, 43, 44)) -> pd.DataFrame:
    """Share of commands caught within each false-alarm budget, mean over seeds, plus both at the loosest
    threshold (0.2)."""
    rows = []
    for arch, training, base in SYSTEMS:
        paths = [config.RESULTS / f"stream-{r}.json" for r in _runs(base, seeds)]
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


def caught_within(base: dict, other: dict, cond: str, budget=10) -> float:
    """Share of commands caught on the `base` stream at the loosest threshold that keeps the `other` stream's false
    alarms within `budget` per hour."""
    words, o = curve(base, cond), curve(other, cond)
    ok = o[o.fa_per_hour <= budget]
    return float(words.loc[words.threshold == ok.threshold.min(), "hit_rate"].iloc[0]) if len(ok) else 0.0


def fa_at_base_budget(base: dict, other: dict, cond: str, budget=10) -> float:
    """False alarms per hour on the `other` stream at the threshold that held the `base` stream to `budget`."""
    th = at_budget(curve(base, cond), budget)["threshold"]
    o = curve(other, cond)
    return float(o.loc[o.threshold == th, "fa_per_hour"].iloc[0]) if th is not None else float("nan")


def oov_table(seeds=(42, 43, 44), budget=10, base_prefix="stream", other_prefix="oov", systems=None) -> pd.DataFrame:
    """Unfamiliar-speech check, mean over seeds, per condition: false alarms on the `other` stream at the threshold
    that held the known-word stream to `budget`, and the commands caught when `other` must stay within `budget`."""
    rows = []
    for arch, training, base in systems or SYSTEMS:
        pairs = [(config.RESULTS / f"{base_prefix}-{r}.json", config.RESULTS / f"{other_prefix}-{r}.json")
                 for r in _runs(base, seeds)]
        if not all(a.exists() and b.exists() for a, b in pairs):
            continue
        loaded = [(json.loads(a.read_text()), json.loads(b.read_text())) for a, b in pairs]
        row = {"model": arch, "training": training}
        for cond in CONDITIONS:
            row[f"{cond}: unfamiliar FA/h at the known-word {budget}/h setting"] = np.mean(
                [fa_at_base_budget(a, b, cond, budget) for a, b in loaded])
            row[f"{cond}: caught with unfamiliar held to {budget}/h"] = np.mean(
                [caught_within(a, b, cond, budget) for a, b in loaded])
        rows.append(row)
    return pd.DataFrame(rows)


HOLDOUT_SYSTEMS = [(arch, "noise, 10 words held out", f"{arch}-official-ho") for arch in ("gru", "lstm", "cnn")]


def report(seeds=(42, 43, 44)) -> str:
    """results/stream_summary.md: the known-word stream, unfamiliar speech (LibriSpeech), and held-out words."""
    md = ("# Streaming: commands caught vs false alarms per hour\n\n"
          f"10 commands, 1 s window every {HOP_S} s, {SMOOTH}-window average, {REFRACTORY_S} s refractory. "
          "Test speakers over held-out noise (cat, tap, pink), quiet = 20 dB, noisy = 5 dB. Mean of seeds "
          f"{', '.join(map(str, seeds))}.\n\n" + _md_table(summary_table(seeds)) + "\n")
    oov = oov_table(seeds)
    if len(oov):
        md += ("\n## Unfamiliar speech (LibriSpeech sentences without commands)\n\n"
               "False alarms per hour on 7.2 h of read speech the models never trained on, and commands caught when the "
               "threshold must keep that under 10 an hour.\n\n" + _md_table(oov) + "\n")
    ami = oov_table(seeds, other_prefix="ami")
    if len(ami):
        md += ("\n## Meetings (AMI conversation, headset mix)\n\n"
               "False alarms per hour on 5.9 h of meeting speech (16 AMI test meetings) with every command, sound-alike "
               "and cut-off word removed, and commands caught when the threshold must keep that under 10 an hour.\n\n"
               + _md_table(ami) + "\n")
    ho = oov_table(seeds, base_prefix="hoknown", other_prefix="hounknown", systems=HOLDOUT_SYSTEMS)
    if len(ho):
        md += ("\n## Held-out words (same recordings, words never trained on)\n\n"
               f"Models trained without {', '.join(data.HOLDOUT_WORDS)}. Known-word stream = test clips of the other "
               "25 words; unfamiliar = test clips of the 10 held-out words.\n\n" + _md_table(ho) + "\n")
    (config.RESULTS / "stream_summary.md").write_text(md)
    return md


