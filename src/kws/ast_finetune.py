"""Fine-tune AST ourselves (Trello #64): AudioSet-pretrained Audio Spectrogram Transformer -> Speech Commands V2-35.

The published reference (ast_ref.py, 98.0% on our official test) was MIT's own fine-tune, which started from
ImageNet-only weights. Here we start from MIT's AudioSet checkpoint (ast-finetuned-audioset-10-10-0.4593), swap the
527-class head for our 35 words, and train on the official training list only (val picks the epoch, test is scored
once). Same data, same test, same speaker-bootstrap CI as every other model in the project.

Input is 1 s of audio = 128 frames (the AudioSet model was trained on 1024-frame / 10 s inputs). Following the AST
paper, the time axis of the position embeddings is cut to the centre 12 positions instead of re-learning them, so the
model runs on 146 patches instead of 1,214 (about 8x cheaper). Front end: the speech-commands feature extractor
(128 mel bins, normalisation stats from Speech Commands *train*), so no test information leaks in.

Weights are saved as safetensors only.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import torch

from . import config, data, evaluate

PRETRAINED = "MIT/ast-finetuned-audioset-10-10-0.4593"
FRONT_END = "MIT/ast-finetuned-speech-commands-v2"   # feature-extractor config only (mel bins, mean/std, 128 frames)
HP = {"epochs": 8, "batch": 64, "lr": 5e-5, "head_lr": 1e-3, "weight_decay": 0.01, "warmup": 0.05,
      "freq_mask": 24, "time_mask": 24, "label_smoothing": 0.1, "max_length": 128}


def _extract(waves: np.ndarray, batch=2048) -> np.ndarray:
    """int16 (N, 16000) -> fp16 (N, 128, 128) AST input features."""
    from transformers import ASTFeatureExtractor
    fe = ASTFeatureExtractor.from_pretrained(FRONT_END)
    assert fe.max_length == HP["max_length"]
    out = np.zeros((len(waves), HP["max_length"], fe.num_mel_bins), np.float16)
    for i in range(0, len(waves), batch):
        w = [x.astype(np.float32) / 32768 for x in waves[i:i + batch]]
        out[i:i + batch] = fe(w, sampling_rate=config.SR, return_tensors="np")["input_values"].astype(np.float16)
    return out


def features(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached AST features, labels and speakers for official train / val / test."""
    path = config.FEATURES / f"ast-official-{split}.npy"
    df = pd.read_csv(config.FEATURES / "index.csv")
    df = df[df["split"] == split].reset_index(drop=True)
    if split == "train":
        y = np.load(config.FEATURES / "official-train-labels.npy")
        assert len(y) == len(df) and (y == df["label"].to_numpy()).all(), "wave cache order != index order"
    if not path.exists():
        if split == "train":
            waves = np.load(config.FEATURES / "official-train-wave.npy", mmap_mode="r")
        else:
            waves = np.stack([np.clip(data.fit_length(data.load_wav(p)) * 32767, -32768, 32767).astype(np.int16)
                              for p in df["path"]])
        t0 = time.time()
        np.save(path, _extract(waves))
        print(f"features {split}: {len(df)} clips in {time.time() - t0:.0f}s -> {path.name}", flush=True)
    return np.load(path, mmap_mode="r"), df["label"].to_numpy(), df["speaker"].to_numpy()


def build_model():
    from transformers import ASTForAudioClassification
    src = ASTForAudioClassification.from_pretrained(PRETRAINED, use_safetensors=True)
    model = ASTForAudioClassification.from_pretrained(
        PRETRAINED, use_safetensors=True, num_labels=len(config.WORDS), max_length=HP["max_length"],
        id2label=dict(enumerate(config.WORDS)), label2id=config.LABEL, ignore_mismatched_sizes=True)
    # Position embeddings: (1, 2 + f*t, d) with f=12 frequency and t=101 time patches -> keep the centre 12 in time.
    old = src.audio_spectrogram_transformer.embeddings.position_embeddings.data
    emb = model.audio_spectrogram_transformer.embeddings
    f_dim, t_new = emb.get_shape(model.config)
    t_old = (old.shape[1] - 2) // f_dim
    grid = old[:, 2:].reshape(1, f_dim, t_old, -1)
    start = t_old // 2 - t_new // 2
    emb.position_embeddings.data = torch.cat([old[:, :2], grid[:, :, start:start + t_new].reshape(1, f_dim * t_new, -1)], 1)
    del src
    return model


def _spec_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """x: (B, T, F). One frequency and one time mask per clip, filled with 0 (the normalised mean)."""
    b, t, f = x.shape
    dev = x.device
    fw = torch.randint(0, HP["freq_mask"] + 1, (b, 1), generator=gen).to(dev)
    f0 = (torch.rand((b, 1), generator=gen).to(dev) * (f - fw)).long()
    tw = torch.randint(0, HP["time_mask"] + 1, (b, 1), generator=gen).to(dev)
    t0 = (torch.rand((b, 1), generator=gen).to(dev) * (t - tw)).long()
    fi, ti = torch.arange(f, device=dev)[None], torch.arange(t, device=dev)[None]
    mf = (fi >= f0) & (fi < f0 + fw)
    mt = (ti >= t0) & (ti < t0 + tw)
    return x.masked_fill(mf[:, None, :] | mt[:, :, None], 0.0)


@torch.no_grad()
def predict(model, x: np.ndarray, batch=256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.asarray(x[i:i + batch], dtype=np.float32)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(input_values=xb).logits.float().argmax(1).cpu().numpy())
    return np.concatenate(out)


def train(seed: int = config.SEED, limit: int | None = None) -> dict:
    from safetensors.torch import save_file
    from . import tracking
    name = "ast-ft-official" + ("" if seed == config.SEED else f"-s{seed}") + (f"-n{limit}" if limit else "")
    torch.manual_seed(seed)
    xtr, ytr, _ = features("train")
    xva, yva, _ = features("val")
    xte, yte, ste = features("test")
    if limit:   # seeded random subset: the caches are sorted by word, so a prefix would hold 3 words
        pick = np.sort(np.random.default_rng(seed).choice(len(xtr), limit, replace=False))
        vpick = np.sort(np.random.default_rng(seed).choice(len(xva), min(limit, len(xva)), replace=False))
        xtr, ytr, xva, yva = xtr[pick], ytr[pick], xva[vpick], yva[vpick]
    model = build_model().cuda()
    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": HP["lr"]}, {"params": head, "lr": HP["head_lr"]}],
                            weight_decay=HP["weight_decay"])
    steps = HP["epochs"] * math.ceil(len(xtr) / HP["batch"])
    warm = max(1, int(steps * HP["warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=HP["label_smoothing"])
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    out_dir = config.MODELS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    best, history, t0 = -1.0, [], time.time()
    with tracking.run(name, {"arch": "ast-ft", "split": "official", "seed": seed}) as trk:
        trk.params({**HP, "pretrained": PRETRAINED, "seed": seed, "n_train": len(xtr)})
        for epoch in range(HP["epochs"]):
            model.train()
            order = rng.permutation(len(xtr))
            tot, cnt = 0.0, 0
            for i in range(0, len(order), HP["batch"]):
                idx = np.sort(order[i:i + HP["batch"]])   # sorted reads from the memmap are faster
                xb = torch.from_numpy(np.asarray(xtr[idx], dtype=np.float32)).cuda()
                yb = torch.from_numpy(ytr[idx]).long().cuda()
                xb = _spec_augment(xb, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_fn(model(input_values=xb).logits.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot, cnt = tot + loss.item() * len(idx), cnt + len(idx)
            val_acc = float((predict(model, xva) == yva).mean())
            history.append({"epoch": epoch + 1, "train_loss": tot / cnt, "val_acc": val_acc,
                            "minutes": (time.time() - t0) / 60})
            trk.metrics({"train_loss": tot / cnt, "val_acc": val_acc}, step=epoch + 1)
            print(f"{name} epoch {epoch + 1}/{HP['epochs']} loss {tot / cnt:.4f} val {val_acc:.4f} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if val_acc > best:
                best = val_acc
                save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"))
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(out_dir / "model.safetensors")))
        model.config.to_json_file(str(out_dir / "config.json"))
        t1 = time.time()
        pred = predict(model, xte)
        res = {"system": name, "arch": "ast-ft", "split": "official", "pretrained": PRETRAINED, "seed": seed,
               **evaluate.summarize(yte, pred, ste), "params": sum(p.numel() for p in model.parameters()),
               "device": "cuda", "best_val_acc": best, "history": history, "hp": HP,
               "train_minutes": round((t1 - t0) / 60, 1), "test_seconds": round(time.time() - t1, 1)}
        trk.metrics({"test_accuracy": res["accuracy"], "best_val_acc": best})
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    return evaluate.write(f"official-{name}", res)
