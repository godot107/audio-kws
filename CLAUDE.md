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
pytest -q                        # 21 tests, ~3 s
python -m kws fetch              # 2.4 GB download + safe extract (tarfile filter="data")
python -m kws prepare            # index.csv + float16 log-mel caches for official and leaky splits (~1.5 min)
python -m kws baseline           # logistic regression, ~10 s
python -m kws train gru          # full schedule, best val epoch kept; --limit N --epochs E for smoke tests
python -m kws eval gru-official  # accuracy + speaker-bootstrap CI, frame shuffle, noise sweep, CPU latency
python -m kws train gru --split leaky && python -m kws eval gru-leaky
python -m kws ast [--limit N]    # published AST checkpoint
python -m kws report             # markdown table
python notebooks/build.py        # executes notebooks/01_eda.ipynb, writes reports/eda_*.png
python notebooks/build_results.py  # executes notebooks/02_results.ipynb from results/*.json
bash scripts/train_all_gpu.sh    # all of phase 1 on the GPU, ~1.5 h
python -m kws prepare-waves      # int16 waveform cache of official-train (2.7 GB), needed by --noise
python -m kws train gru --noise --seed 43   # noise-augmented, run name gru-official-noise-s43 by convention
bash scripts/phase2_gpu.sh       # phase 2: noise training x 3 seeds + clean seeds 43/44, ~4.5 h, resumable
python -m kws stream <run>...    # streaming FA/h test -> results/stream-<run>.json (~1 min/model on GPU; --limit-s N smoke)
python -m kws stream-report      # results/stream_summary.md (mean of seeds 42/43/44), incl. the unfamiliar-speech table
python -m kws fetch-librispeech  # dev-clean + test-clean (~700 MB, sha256 from torchaudio) into data/raw/librispeech
python -m kws stream --oov <run>...   # unfamiliar-speech stream -> results/oov-<run>.json (~1 min/model)
python -m kws attention          # reports/results_attention.png (GRU attention over 4 test clips, CPU is fine)
bash scripts/phase3_gpu.sh       # phase 3: --stream training x 3 seeds + eval + stream test, ~3.1 h, resumable
python -m kws train gru --holdout --seed 43   # phase 4: 10 words (data.HOLDOUT_WORDS) never trained on -> gru-official-ho-s43
python -m kws stream --kind known-ho|unknown-ho <run>...   # -> results/hoknown-<run>.json / hounknown-<run>.json
bash scripts/phase4_gpu.sh       # phase 4: 3 archs x 3 seeds + eval + both held-out streams, ~2.3 h
python -m kws fetch-librispeech --train   # train-clean-100 (6.3 GB) for training negatives
python -m kws prepare-negatives  # 120k 1 s LibriSpeech pieces -> data/features/libri-neg-wave.npy (int16, 3.8 GB)
python -m kws train gru --negatives       # phase 5: noise + "none" from LibriSpeech pieces -> gru-official-neg
python -m kws framegru train|stream --run framegru-official [--kind oov]  # phase 6: frame-by-frame causal GRU
bash scripts/phase5_6_gpu.sh     # phases 5-6 + re-evals of the 10 "none"-class models, ~6.5 h
bash scripts/phase6b_gpu.sh       # FrameGRU v2 (multi-word sequences) x 3 seeds + both streams, ~2.5 h
python -m kws fetch-ami          # AMI test meetings (16 x headset mix, ~1 GB) + annotations, sha256 pinned in config
bash scripts/phase7_gpu.sh       # phase 7: meeting stream (--kind meetings -> results/ami-<run>.json) for -noise/-neg/framegru2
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
- **Patience 0 by default:** with a one-cycle schedule, early stopping cut runs before the low-learning-rate
  end (same trap as pet-cnn). Every run trains the full schedule and keeps the best validation epoch.
- **MLflow** (`tracking.py`): experiment `audio-kws` in `mlflow.db` (gitignored); per-epoch loss/accuracy/lr.
  Optional: training warns and continues if MLflow is missing or fails.
- **Noise training uses only `data.TRAIN_NOISES`** (dishes, exercise bike, white noise), mixed in the waveform
  domain at 0-20 dB for 80% of clips, then log-mel on the GPU. `HELDOUT_NOISES` (cat, tap, pink) are test-only.
- **Seeds:** default 42 reproduces phase 1 exactly; seed comparisons are paired by seed, t(0.975, 2) = 4.303.
- **Streaming test (`stream.py`):** all test clips, shuffled into 3 streams (one per held-out noise), 0.5-2 s pauses,
  at 20 and 5 dB (same layout, only the bed changes). Window 1 s every 0.1 s; log-mel computed over the whole stream
  then sliced (edge frames see real audio). Smoothed over 3 windows, 1 s refractory. Hit = right command while said
  or up to 1 s after; everything else is a false alarm (other_word / pause / wrong_command). Thresholds 0.2-0.9999.
  The CNN batch of 1024 windows needs ~1.2 GB GPU memory; it hit a recoverable OOM warning with other apps loaded.
- **Stream-aware training (`--stream`, implies `--noise`):** 36 classes (`config.NONE` = 35). Each clip is cut into a
  1 s window from [1 s silence | clip | 1 s silence]: 70% whole word anywhere, 15% at most 20% of the word (head or
  tail) -> none, 15% noise only -> none. Word extent = 10 ms frames within 30 dB of the clip peak. Noise SNR is set
  from the clip's own speech power. `train.load` reads `n_classes` from config.json. Result: no gain (see TODO).
- **Unfamiliar speech (`stream.oov_streams`):** LibriSpeech sentences with no word in `OOV_BAN` (commands + know/write/
  wright/rite), each scaled to the mean power of Speech Commands test clips, same pauses and noise beds; 3,858 sentences,
  7.2 h speech, 8.6 h stream per condition. Only used as negatives; never for training (dev/test subsets).
- **Held-out words (`--holdout`, implies `--noise`):** trains on the 25 words minus `data.HOLDOUT_WORDS` (bed, bird, dog,
  forward, house, marvin, seven, six, three, two); labels are remapped into `hp.vocab`, and evaluate maps outputs back
  to global labels and tests on known words only. Macro F1 is over the classes present; per-word recall comes from
  `correct` (sklearn's confusion matrix drops "none" = -1 predictions). Result 2026-10-23: held-out words fire ~10x
  more than trained non-command words for every model, but the CNN is no worse than the GRU there, so its LibriSpeech
  gap is the recording, not unknown words.
- **LibriSpeech negatives (`--negatives`):** `neg_p` 0.25 of training clips are swapped for a train-clean-100 piece
  scaled to that clip's power, labelled none. `oov_utterances` reads only `config.LIBRI_SUBSETS` (dev/test-clean) so
  the training subset can never leak into the unfamiliar-speech test.
- **FrameGRU (`framewise.py`):** unidirectional 2x160 GRU, 257k params, one posterior per 10 ms frame. Streams are processed
  in 120 s segments with 2 s warm-up (batch of 4 segments; 16 hit OOM on the 8.6 h stream); every 10th frame's posterior is
  scored with the same `detect` (`t0 = HOP_S`). v1 (`framegru-official*`, commit 5ecd6d3) trained on 2 s sequences with one
  word: its state drifted on a stream (10% caught at 10 FA/h; resetting every 1-2 s recovered ~25/28 on a 3-min sample).
  v2 (`framegru2-official*`): 6 s sequences of 3 items (clip / LibriSpeech piece / silence) with 0.2-1.5 s gaps, target =
  the word for 0.25 s after it ends, else none. Result: 50% / 19% caught at 10 FA/h (quiet / noisy) vs 88% / 61% for the
  windowed gru-official-neg; much cheaper, not yet competitive.
- **Phase 5 result (2026-10-23):** LibriSpeech negatives lift commands caught with unfamiliar speech held to 10 FA/h by
  +17 to +38 points (GRU 75 -> 92% quiet); cost ~0.5 pt on clips and ~6 pts on the noisy known-word stream for the RNNs.
- **Meeting stream (`stream.ami_segments`, phase 7):** AMI's 16 standard ASR test meetings, headset mix, all speakers.
  Word stretches (gaps < 0.5 s merged) minus 0.5 s around every `OOV_BAN` or truncated word, cut into 1-20 s pieces:
  3,842 segments, 5.9 h of speech. "yeah", laughter and crosstalk stay in. Same layout and levels as the LibriSpeech
  stream (`speech_streams`). AMI has no published checksums, so ours are pinned (trust on first download, 2026-10-23).
- **`--limit` is a seeded random subset.** The caches are sorted by word, so a prefix would hold 3 words.

## Environment notes

- GPU: GTX 1660 (6 GB, shared with other apps). Phase 1 ran on it on 2026-10-22: GRU/LSTM ~16-21 s/epoch,
  CNN ~58 s/epoch. Use `--device cuda` so a missing GPU stops the run instead of falling back to CPU. fp32.
- torchaudio is used for transforms only (2.11 next to torch 2.14 works for that); audio I/O is soundfile.
