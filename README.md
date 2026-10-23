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

### Always listening: false alarms per hour

A device doesn't get one neatly centred word at a time; it hears a continuous stream. So every test clip was
laid end to end with short pauses over one of the unseen noises, about 6.8 hours per condition. A
one-second window slides along every tenth of a second. Ten words are commands (yes, no, up, down, left,
right, on, off, stop, go), and the other 25 should be ignored. Any firing that doesn't name the command being
said is a false alarm.

| Model | Quiet (speech 20 dB above noise): caught at ≤ 10 false alarms/hour | Noisy (5 dB): same |
|---|---|---|
| GRU, clean-trained | 80.0% | 35.5% |
| LSTM, clean-trained | 75.8% | 31.5% |
| CNN, clean-trained | 85.5% | 50.1% |
| GRU, noise-trained | **89.6%** | 66.3% |
| LSTM, noise-trained | **89.8%** | 65.8% |
| CNN, noise-trained | 88.8% | **69.0%** |

(Means of three seeds. Full table, including 1 false alarm/hour: `results/stream_summary.md`.)

![Commands caught against false alarms per hour](reports/results_streaming.png)

8. **97% on clips is not 97% on a stream.** At the loosest setting the models still miss 3–5% of commands
   in quiet, and fire falsely 240–580 times an hour. Held to 10 false alarms an hour, the best catch about
   89% in quiet and 66–69% in noise. Held to 1 an hour, 64–72% in quiet.
9. **The false alarms come from other words, not from the noise.** At usable settings almost none happen
   during the pauses. They happen while someone says a different, similar word: "left" heard in "learn",
   "stop" in "dog", "off" in "on" or "up" (noise-trained GRU, quiet).
10. **Streaming is where the CNN's lead was hiding.** Trained on clean audio, the CNN catches 5.5 points more
    than the GRU in quiet (95% interval 4.4–6.7) and 14.6 more in noise (11.1–18.1). That is much more than
    its 0.4-point lead on clips. After noise training the gap disappears: −0.8 points in quiet (−3.3 to +1.7)
    and +2.7 in noise (−6.6 to +11.9). With noise training, an RNN is enough here too.
11. **Noise training matters even more for streaming.** In noise at 10 false alarms an hour it adds 31 points
    for the GRU, 34 for the LSTM and 19 for the CNN.

12. **Training for the stream didn't help (phase 3).** I re-trained each model on one-second windows cut
    with the word anywhere in them, plus a 36th answer, "none", for windows holding at most a fifth of a word
    or only noise. It cut false alarms at the loosest setting (GRU: from 371 to 254 an hour during other
    words). But at 10 false alarms an hour it caught no more commands than plain noise training: between 0.8 points
    more and 5.1 fewer (only the GRU in quiet is clearly worse, −2.0, 95% interval −3.6 to −0.5), and it cost 0.3–0.5
    points on clips. It fixed partial words and noise, which weren't the problem. The false alarms that remain are
    similar-sounding words, and "none" doesn't teach the model to tell "left" from "learn".

Limits: all 35 words were in training, so the "other words" are words the model knows. Everyday speech is
mostly words it doesn't, which would likely cause more false alarms. At 1 false alarm per hour each condition
allows only about 7, so those numbers are coarse.

## Method

- **Data:** Speech Commands v0.02, 105,835 clips, 2,618 speakers, CC BY 4.0. Downloaded at runtime; never committed.
- **Split:** the official lists put each speaker in exactly one of train/val/test (verified: 0 of 250 test
  speakers in train). Full 30-epoch schedule, weights from the best validation epoch; test touched once.
- **Input:** 40-band log-mel, 10 ms hop, 101 frames; identical for every model we train.
- **Models:** bidirectional GRU/LSTM with attention pooling; a 3-block CNN; logistic regression baseline.
- **Evaluation:** accuracy with a speaker-level bootstrap 90% CI, macro F1, per-word recall, confusions,
  frame-shuffle ablation, a noise sweep (6 recordings x 20/10/5/0 dB, none seen in training), CPU latency,
  and a streaming test (commands caught vs false alarms per hour on continuous test-speaker audio).
- **Weights:** safetensors + JSON config. No pickle anywhere.

## Run

See `CLAUDE.md`. `pytest -q` runs 19 unit tests in about 3 seconds.

## Data and license

Pete Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018, CC BY 4.0.
