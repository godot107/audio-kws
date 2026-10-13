# audio-kws

Trello #47 RNN Project + #46 RNN for audio classification + #64 Audio classification with transformers.
**Question: how far does a small recurrent model get on spoken keywords, does it really use time order,
and what do you pay (parameters, latency) for the last few points a CNN or transformer adds?**

Data: Speech Commands v0.02 (Warden 2018, CC BY 4.0): 105,835 one-second clips, 35 words, 2,618 speakers.
Downloaded at runtime (2.4 GB) into `data/` (gitignored); never committed.

| System | What it is |
|---|---|
| `logreg-mfcc` | logistic regression on MFCC mean/std: bag of frames, no time order |
| `gru-official`, `lstm-official` | 2-layer bidirectional GRU/LSTM over 101 log-mel frames + attention pooling |
| `cnn-official` | small 3-block 2-D CNN on the same log-mel |
| `*-leaky` | the same model on a random clip-level split (same voices in train and test) |
| `ast-reference` | `MIT/ast-finetuned-speech-commands-v2` (87M), scored only, official split only |

## Run

```bash
source .venv/bin/activate        # own venv: torch/torchaudio cu130 + requirements.txt, pip install -e .
pytest -q                        # 12 tests, ~3 s
python -m kws fetch              # 2.4 GB download + safe extract (tarfile filter="data")
python -m kws prepare            # index.csv + float16 log-mel caches for official and leaky splits (~1.5 min)
python -m kws baseline           # logistic regression, ~10 s
python -m kws train gru          # early stopping on val loss; --limit N --epochs E for smoke tests
python -m kws eval gru-official  # accuracy + speaker-bootstrap CI, frame shuffle, noise sweep, CPU latency
python -m kws train gru --split leaky && python -m kws eval gru-leaky
python -m kws ast [--limit N]    # published AST checkpoint
python -m kws report             # markdown table
python notebooks/build.py        # executes notebooks/01_eda.ipynb, writes reports/eda_*.png
```

## Key decisions

- **No speaker leakage:** official `validation_list.txt` / `testing_list.txt` hash the speaker id; verified
  0 of 250 test speakers appear in train. The `leaky` split exists only as the contrast (2,281 of 2,294 overlap).
- **Same input for every model:** 40-band log-mel, 25 ms window, 10 ms hop, 101 frames (`config.py` is the
  single source of truth). Per-band normalisation is fitted on train and stored in the model buffers.
- **Augmentation:** time shift ±100 ms + one time mask + one frequency mask. No noise mixing in training,
  so the noise sweep tests generalisation (all six `_background_noise_` files are test-only).
- **No pickle:** weights are safetensors + `config.json`; loading rebuilds the architecture and loads strictly.
  Feature caches are `.npy` loaded with `allow_pickle=False`.
- **`--limit` is a seeded random subset.** The caches are sorted by word, so a prefix would hold 3 words.

## Environment notes

- GPU: GTX 1660. On 2026-10-13 `nvidia-smi` reported "Driver/library version mismatch"; **reboot before full
  training.** `train.device()` falls back to CPU: GRU ≈ 4 min/epoch on CPU (12 threads), CNN ≈ 10 min/epoch.
- torchaudio is used for transforms only (2.11 next to torch 2.14 works for that); audio I/O is soundfile.
