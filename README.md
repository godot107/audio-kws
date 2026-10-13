# Is an RNN enough? Keyword spotting on Speech Commands

A small recurrent network listens to one second of audio and says which of 35 words was spoken. This project asks
three questions that the usual leaderboards skip:

1. **Does the RNN actually use time order?** Shuffle the frames of each test clip and see what survives.
2. **How much does a speaker leak inflate the score?** The same model on a random split, where the same voices
   are in train and test.
3. **What do the last few points cost?** Parameters and single-thread CPU latency for a GRU, a small CNN and an
   87M-parameter Audio Spectrogram Transformer, and how each holds up in real background noise.

## Status

Scaffolded and smoke-tested on CPU; full training waits on the GPU (see `TODO.md`).

| System | Test accuracy | Note |
|---|---|---|
| Chance | 0.029 | 35 words |
| Logistic regression on MFCC mean/std (no time order) | **0.393** | full test set, 11,005 clips |
| GRU, smoke run (8k clips, 4 epochs) | 0.620 | frames shuffled: 0.130 |
| AST checkpoint (published, not retrained) | 0.963 | 300-clip smoke |

## Method

- **Data:** Speech Commands v0.02, 105,835 clips, 2,618 speakers, CC BY 4.0. Downloaded at runtime; never committed.
- **Split:** the official lists put each speaker in exactly one of train/val/test (verified: 0 of 250 test
  speakers in train). Early stopping on validation loss; test touched once.
- **Input:** 40-band log-mel, 10 ms hop, 101 frames; identical for every model we train.
- **Models:** bidirectional GRU/LSTM with attention pooling; a 3-block CNN; logistic regression baseline.
- **Evaluation:** accuracy with a speaker-level bootstrap 90% CI, macro F1, per-word recall, confusions,
  frame-shuffle ablation, a noise sweep (6 recordings x 20/10/5/0 dB, none seen in training), CPU latency.
- **Weights:** safetensors + JSON config. No pickle anywhere.

## Run

See `CLAUDE.md`. `pytest -q` runs 12 unit tests in about 3 seconds.

## Data and license

Pete Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018, CC BY 4.0.
