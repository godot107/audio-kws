# Is an RNN enough? Keyword spotting on Speech Commands

A small recurrent network listens to one second of audio and says which of 35 words was spoken. This project asks
three questions that the usual leaderboards skip:

1. **Does the RNN actually use time order?** Shuffle the frames of each test clip and see what survives.
2. **How much does a speaker leak inflate the score?** The same model on a random split, where the same voices
   are in train and test.
3. **What do the last few points cost?** Parameters and single-thread CPU latency for a GRU, a small CNN and an
   87M-parameter Audio Spectrogram Transformer, and how each holds up in real background noise.

## What we found

Trained on a GTX 1660 (about 1.5 hours for all five models). Test set: the official list, 11,005 clips from 250
speakers the models never heard. Walkthrough with charts: [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb).

| System | Test accuracy (90% range) | Parameters | CPU time per clip | Frames shuffled | Noise as loud as speech |
|---|---|---|---|---|---|
| Chance | 0.029 | | | | |
| Logistic regression, no time order | 0.393 | 1k | | 0.393 | |
| GRU (recurrent) | 0.967 (0.960–0.974) | 436k | 9.1 ms | 0.195 | 0.571 |
| LSTM (recurrent) | 0.968 (0.960–0.974) | 579k | 2.9 ms | 0.203 | 0.495 |
| Small CNN | **0.971** (0.964–0.977) | 291k | 4.3 ms | 0.259 | **0.756** |
| AST transformer (published, scored only) | **0.980** (0.974–0.985) | 85,395k | 342 ms | | |

1. **Is an RNN enough? Yes, on clean audio.** The GRU and LSTM reach about 97%, tied with the small CNN (the
   ranges overlap). The 85-million-parameter transformer adds about one point, for 150–300 times the parameters
   and 40–120 times the CPU time.
2. **They really use time order.** Shuffling the frames of each clip drops every trained model from about 97% to
   20–26%, below the 39% of a model that never sees order at all.
3. **No speaker leak here.** On a random split, where the same voices are in training and test, the GRU scores
   0.965 and the CNN 0.964: no higher than on unseen voices. With 2,618 speakers saying single short words, the
   models learn the words, not the voices. (The two test sets differ, so this is not a paired comparison.)
4. **Noise is where they differ.** Mixed with background sounds they never trained on, at equal loudness, the
   CNN keeps 76% on average; the GRU keeps 57% and the LSTM 50%. White noise is the worst case for the RNNs (42% and 32%).
5. **The hard words are the same for everyone,** transformer included: *tree*/*three*, *forward*/*four*,
   *learn*/*left*.

### Phase 2: training with noise, and three seeds per model

Each model was trained three times (different random starts), both as above and with background noise mixed
into training clips. Only three of the six noise recordings were used in training (dishes, an exercise bike,
white noise); the test below uses the other three (a cat, a running tap, pink noise), which no model heard.

| Model | Clean accuracy | Clean, noise-trained | Unseen noise as loud as speech | Same, noise-trained |
|---|---|---|---|---|
| GRU | 96.8% | 96.4% | 62.5% | **85.7%** |
| LSTM | 96.7% | 96.4% | 56.7% | **85.9%** |
| Small CNN | 97.2% | 96.2% | 78.0% | **88.2%** |

(Means of three seeds.)

6. **Training with noise is the biggest single improvement in this project.** In loud noise the model has
   never heard, the GRU goes from 63% to 86% and the LSTM from 57% to 86%. It costs 0.3–0.9 points on clean
   audio.
7. **The tie was nearly a tie.** With three seeds, the runs vary by only about 0.1 points, so a small gap shows
   up: the CNN is ahead by 0.4 points on clean audio (95% interval 0.2–0.6) and 2–2.5 points in loud unseen
   noise. GRU and LSTM can't be told apart. The answer to "is an RNN enough?" stays yes, but if you ship one
   small model, ship the noise-trained CNN.

Limits: three seeds per model, and all runs share one test set, so test-set sampling (about ±0.7 points)
comes on top of the seed intervals. Pink noise is similar to the white noise used in training; the cat and the
tap are the stronger test, and they improved too. CPU latency is one thread, median of 200 passes; the GRU
was 3 times slower than the larger LSTM in repeated measurements, which points at PyTorch's CPU kernels
rather than the architecture.

## Method

- **Data:** Speech Commands v0.02, 105,835 clips, 2,618 speakers, CC BY 4.0. Downloaded at runtime; never committed.
- **Split:** the official lists put each speaker in exactly one of train/val/test (verified: 0 of 250 test
  speakers in train). Full 30-epoch schedule, weights from the best validation epoch; test touched once.
- **Input:** 40-band log-mel, 10 ms hop, 101 frames; identical for every model we train.
- **Models:** bidirectional GRU/LSTM with attention pooling; a 3-block CNN; logistic regression baseline.
- **Evaluation:** accuracy with a speaker-level bootstrap 90% CI, macro F1, per-word recall, confusions,
  frame-shuffle ablation, a noise sweep (6 recordings x 20/10/5/0 dB, none seen in training), CPU latency.
- **Weights:** safetensors + JSON config. No pickle anywhere.

## Run

See `CLAUDE.md`. `pytest -q` runs 12 unit tests in about 3 seconds.

## Data and license

Pete Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018, CC BY 4.0.
