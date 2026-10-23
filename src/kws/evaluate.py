"""Score a system on the test split and write results/<split>-<system>.json.

Beyond accuracy:
- 90% CI from a *speaker-level* bootstrap (clips from one voice are correlated);
- per-word recall and the most-confused word pairs;
- frame-shuffle ablation: shuffle the 101 frames of each test clip. A model that really uses time
  order should collapse; a bag-of-frames model shouldn't care;
- noise sweep: accuracy at fixed SNRs with each of the six background recordings (none used in
  training);
- size and CPU latency at batch size 1 (what an always-listening device pays).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score

from . import config, data, features

SNRS = [20, 10, 5, 0]
NOISE_CLIPS = 2000           # fixed random subset of test clips for the noise sweep


def test_index(split="official"):
    df = pd.read_csv(config.FEATURES / "index.csv")
    if split == "leaky":
        df = data.leaky_split(df)
    return df[df["split"] == "test"].reset_index(drop=True)


def speaker_bootstrap(correct: np.ndarray, speakers: np.ndarray, n_boot=1000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(speakers, return_inverse=True)
    hits, counts = np.bincount(inv, weights=correct), np.bincount(inv)
    draws = rng.integers(0, len(codes), (n_boot, len(codes)))
    acc = hits[draws].sum(1) / counts[draws].sum(1)
    return [float(np.quantile(acc, 0.05)), float(np.quantile(acc, 0.95))]


def summarize(y, pred, speakers):
    correct = (pred == y).astype(float)
    present = np.unique(y)                      # words in this test set (phase-4 models skip their held-out words)
    cm = confusion_matrix(y, pred, labels=range(len(config.WORDS)))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:10], off.shape))[0]
    return {
        "accuracy": float(correct.mean()), "accuracy_ci90": speaker_bootstrap(correct, speakers),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        # from `correct`, not the confusion matrix: sklearn drops clips answered "none" (-1) from it
        "per_word_recall": {config.WORDS[i]: float(correct[y == i].mean()) for i in present},
        "top_confusions": [{"true": config.WORDS[i], "pred": config.WORDS[j], "n": int(off[i, j])} for i, j in top],
        "confusion": cm.tolist(), "n": int(len(y)),
    }


def write(name, payload):
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    p = config.RESULTS / f"{name}.json"
    p.write_text(json.dumps(payload, indent=1))
    s = payload
    print(f"{s['system']:22s} acc {s['accuracy']:.4f} [{s['accuracy_ci90'][0]:.4f}, {s['accuracy_ci90'][1]:.4f}]  "
          f"macro F1 {s['macro_f1']:.4f}  -> {p.name}")
    return payload


def shuffle_frames(x: np.ndarray, seed=config.SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = np.stack([rng.permutation(x.shape[2]) for _ in range(len(x))])
    return np.take_along_axis(np.asarray(x), perm[:, None, :], axis=2)


def noisy_features(paths, noise, snr, seed=config.SEED):
    rng = np.random.default_rng(seed)
    waves = [features.add_noise(data.load_wav(p), noise, snr, rng) for p in paths]
    return features.logmel(np.stack(waves))


def cpu_latency_ms(fn, example, n=200):
    """Median wall time of one forward pass on one clip, single CPU thread (device-like)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for _ in range(10):
            fn(example)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn(example)
            ts.append(time.perf_counter() - t0)
    finally:
        torch.set_num_threads(threads)
    return float(np.median(ts) * 1000)


def neural(run: str, ablations=True):
    from . import train as tr
    model, meta = tr.load(run)
    dev = tr.device()
    model.to(dev)
    split = meta["split"]
    df = test_index(split)
    x, y = features.load_cache(f"{split}-test")
    vocab = tr.vocab(meta)
    to_global = np.array([config.LABEL.get(w, -1) for w in vocab])       # model output -> word label; "none" -> -1
    known = np.isin(y, to_global[to_global >= 0])
    if not known.all():                         # phase 4: score only the words the model was trained on
        df, x, y = df[known].reset_index(drop=True), np.asarray(x)[known], y[known]
    guess = lambda xx: to_global[tr.predict(model, xx, dev).argmax(1).numpy()]
    pred = guess(x)
    out = {"system": run, "arch": meta["arch"], "split": split, "seed": meta["hp"].get("seed", config.SEED),
           "train_noises": meta["hp"].get("noise"), "stream_aware": bool(meta["hp"].get("stream")),
           "holdout": meta["hp"].get("holdout"), "negatives": bool(meta["hp"].get("negatives")),
           "answered_none": float((pred == -1).mean()),
           **summarize(y, pred, df["speaker"].to_numpy()),
           "params": meta["params"], "size_mb": (config.MODELS / run / "model.safetensors").stat().st_size / 1e6}
    if ablations:
        sp = guess(shuffle_frames(x))
        out["shuffled_frames_accuracy"] = float((sp == y).mean())
        rng = np.random.default_rng(config.SEED)
        sub = np.sort(rng.choice(len(df), NOISE_CLIPS, replace=False))
        paths = df["path"].to_numpy()[sub]
        sweep = {}
        for name, noise in data.noises().items():
            sweep[name] = {}
            for snr in SNRS:
                xn = noisy_features(paths, noise, snr)
                sweep[name][snr] = float((guess(xn) == y[sub]).mean())
        out["noise_sweep"] = sweep
        out["clean_subset_accuracy"] = float((pred[sub] == y[sub]).mean())
    cpu = model.cpu().eval()
    ex = torch.from_numpy(np.asarray(x[:1], dtype=np.float32))
    with torch.no_grad():
        out["cpu_latency_ms"] = cpu_latency_ms(cpu, ex)
    return write(f"{split}-{run}", out)


def baseline(split="official"):
    """Logistic regression on MFCC mean/std: no time order at all."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    xtr, ytr = features.load_cache(f"{split}-train")
    x, y = features.load_cache(f"{split}-test")
    stats = lambda a: np.concatenate([features.mfcc_stats(np.asarray(a[i:i + 4096], dtype=np.float32))
                                      for i in range(0, len(a), 4096)])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    t0 = time.time()
    clf.fit(stats(xtr), ytr)
    pred = clf.predict(stats(x))
    df = test_index(split)
    out = {"system": "logreg-mfcc", "arch": "logreg", "split": split, **summarize(y, pred, df["speaker"].to_numpy()),
           "params": int(clf[-1].coef_.size + clf[-1].intercept_.size), "train_seconds": time.time() - t0}
    out["shuffled_frames_accuracy"] = out["accuracy"]          # invariant by construction
    return write(f"{split}-logreg-mfcc", out)


def report(split="official"):
    rows = []
    for p in sorted(config.RESULTS.glob(f"{split}-*.json")):
        r = json.loads(p.read_text())
        ci = r["accuracy_ci90"]
        sweep = r.get("noise_sweep") or {}
        at0 = lambda names: np.mean([sweep[k]["0"] for k in names]) if sweep else float("nan")
        name = p.stem.removeprefix(f"{split}-")          # file name, so the 300-clip AST smoke gets its own label
        rows.append(f"| {name} | {r['accuracy']:.3f} | {ci[0]:.3f}–{ci[1]:.3f} | {r['macro_f1']:.3f} "
                    f"| {r.get('shuffled_frames_accuracy', float('nan')):.3f} "
                    f"| {at0(data.TRAIN_NOISES):.3f} | {at0(data.HELDOUT_NOISES):.3f} "
                    f"| {r['params'] / 1e3:,.0f}k | {r.get('cpu_latency_ms', float('nan')):.2f} |")
    head = ("| System | Accuracy | 90% CI (speaker bootstrap) | Macro F1 | Frames shuffled "
            "| 0 dB, 3 training noises | 0 dB, 3 held-out noises | Params | CPU ms/clip |\n"
            "|---|---|---|---|---|---|---|---|---|")
    table = head + "\n" + "\n".join(rows)
    print(table)
    return table


def attention_figure(run="gru-official-noise", words=("yes", "three", "forward", "learn"), seed=config.SEED):
    """reports/results_attention.png: log-mel of one test clip per word with the RNN's attention weights over time."""
    from matplotlib.figure import Figure
    from . import train as tr
    model, meta = tr.load(run)
    df = test_index("official")
    x, y = features.load_cache("official-test")
    rng = np.random.default_rng(seed)
    fig = Figure(figsize=(10, 2.6 * ((len(words) + 1) // 2)))
    axes = fig.subplots((len(words) + 1) // 2, 2).ravel()
    for ax, w in zip(axes, words):
        i = int(rng.choice(np.flatnonzero(y == config.LABEL[w])))
        xi = torch.from_numpy(np.asarray(x[i:i + 1], dtype=np.float32))
        att = model.attention(xi)[0].numpy()
        with torch.no_grad():
            pred = config.WORDS[int(model(xi).argmax())]
        t = np.arange(config.N_FRAMES) * config.HOP / config.SR
        ax.imshow(x[i].astype(np.float32), origin="lower", aspect="auto", cmap="Greys",
                  extent=[0, t[-1], 0, config.N_MELS])
        ax2 = ax.twinx()
        ax2.plot(t, att, color="#d1242f", lw=1.6)
        ax2.set_ylim(0, att.max() * 1.15); ax2.set_yticks([])
        ax.set_title(f'"{w}" (model says "{pred}")', loc="left", fontsize=9)
        ax.set_yticks([]); ax.set_xlabel("seconds", fontsize=8)
    fig.suptitle(f"{run}: where the attention looks (red) over the spectrogram", fontsize=10)
    fig.tight_layout()
    out = config.REPORTS / "results_attention.png"
    fig.savefig(out, dpi=120)
    return out
