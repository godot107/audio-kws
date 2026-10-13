"""Published reference: MIT's Audio Spectrogram Transformer fine-tuned on Speech Commands V2-35.

We don't train this one; it's the "what does a large pretrained transformer get?" ceiling.
The checkpoint was fine-tuned on the official training list (Gong et al., 2021), so scoring it on
the official test list is clean. Scoring it on the *leaky* split would not be, so we don't.
It uses its own front end (128 mel bins), not our 40-band cache, so it reads raw audio.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import config, data, evaluate

CHECKPOINT = "MIT/ast-finetuned-speech-commands-v2"


def run(limit=None, batch=32):
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    from . import train as tr
    dev = tr.device()
    fe = ASTFeatureExtractor.from_pretrained(CHECKPOINT)
    model = ASTForAudioClassification.from_pretrained(CHECKPOINT, use_safetensors=True).to(dev).eval()
    to_ours = {i: config.LABEL.get(lbl.lower(), -1) for i, lbl in model.config.id2label.items()}
    df = evaluate.test_index("official")
    if limit:
        df = df.sample(limit, random_state=config.SEED).reset_index(drop=True)
    preds, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(df), batch):
            waves = [data.load_wav(p) for p in df["path"].iloc[i:i + batch]]
            inp = fe(waves, sampling_rate=config.SR, return_tensors="pt").to(dev)
            logits = model(**inp).logits.float().cpu()
            # restrict to the 35 words (the checkpoint may carry extra labels)
            keep = [j for j in range(logits.shape[1]) if to_ours[j] >= 0]
            best = logits[:, keep].argmax(1).numpy()
            preds.extend(to_ours[keep[b]] for b in best)
    pred, y = np.array(preds), df["label"].to_numpy()
    out = {"system": "ast-reference", "arch": "ast", "split": "official", "checkpoint": CHECKPOINT,
           **evaluate.summarize(y, pred, df["speaker"].to_numpy()),
           "params": sum(p.numel() for p in model.parameters()), "device": dev.type,
           "seconds": time.time() - t0, "limit": limit}
    cpu = model.cpu()
    ex = fe([data.load_wav(df["path"].iloc[0])], sampling_rate=config.SR, return_tensors="pt")
    with torch.no_grad():
        out["cpu_latency_ms"] = evaluate.cpu_latency_ms(lambda e: cpu(**e), ex, n=30)
    return evaluate.write("official-ast-reference" + (f"-n{limit}" if limit else ""), out)
