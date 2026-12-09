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
| AST fine-tuned here (3 seeds, AudioSet start, 8 epochs) | 0.971 (0.970–0.971 across seeds) | 85,395k | 342 ms | | |

1. **Is an RNN enough? Yes, on clean audio.** The GRU and LSTM reach about 97%, tied with the small CNN (the
   ranges overlap). The 85-million-parameter transformer adds about one point, for 150–300 times the parameters
   and 40–120 times the CPU time. Fine-tuning the same AST architecture ourselves (from AudioSet
   weights, 8 epochs, 35 min on one GPU) gave 0.971 on all three seeds: no better than the small CNN. The published
   point comes from a longer recipe, not the architecture alone.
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
   noise. GRU and LSTM can't be told apart. On clips alone, the noise-trained CNN would be the one to ship;
   finding 13 reverses that once the device has to ignore unfamiliar speech.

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

13. **Unfamiliar speech is the real test, and on audiobooks the recurrent models win** (but not on conversation: see 18). I added 7.2 hours of read
    audiobook speech (LibriSpeech) with every sentence containing a command or a sound-alike removed, at the same
    loudness over the same noises (8.6 hours of stream per condition). Every firing there is a false alarm.
    - At the setting that gave 10 false alarms an hour on known words, unfamiliar speech triggers **48–113 an
      hour** in quiet, 5 to 11 times more.
    - Set the threshold so unfamiliar speech stays within 10 an hour, and the noise-trained models catch 75% (GRU), 72%
      (LSTM) and **59% (CNN)** of commands in quiet; 49%, 46% and 32% in noise.
    - The CNN, ahead on known words, is now 15.4 points *behind* the GRU in quiet (95% interval −19.8 to
      −11.0) and 17.6 behind in noise (−23.9 to −11.4). It is quicker to mistake unfamiliar words for commands.
    - The "none" class of phase 3 still doesn't help (−0.9 to −4.9 points).

![Attention weights of the GRU](reports/results_attention.png)

14. **Where the GRU looks.** Its attention puts nearly all the weight on a 0.1–0.2 s stretch inside each word,
    never on the silence around it (four example clips). Because the GRU reads in both directions, the state at that peak already
    carries the whole word, so this shows where it summarises rather than all it hears.

15. **The CNN's problem is the different recording, not the unknown words (phase 4).** To separate the two, I
    re-trained each noise model (3 seeds) without 10 of the 25 non-command words: *bed, bird, dog, forward, house,
    marvin, seven, six, three, two*. Clip accuracy stayed at 96.3–97.2%. Then I streamed those 10 words, which
    were recorded exactly like the rest.
    - Unknown words are expensive for every model. At the setting that gives 10 false alarms an hour on known
      words, **3.4–5.6 in every 100** held-out words set off a command in quiet. For the non-command words the
      models trained on, it is 0.3–0.4 in 100, about ten times fewer.
    - The CNN is no worse than the GRU here. In quiet it fires on 3.4 in 100 held-out words against the GRU's 4.0
      (difference −0.6, 95% interval −2.6 to +1.4). With held-out words held to 10 false alarms an hour, it
      catches 75% of commands against 67% (+8.2, −9.4 to +25.8) in quiet, and 52% against 53% (−1.0, −6.6 to
      +4.6) in noise. Both intervals rule out the 11–24 point gap in finding 13.
    - So the CNN's weakness on LibriSpeech comes from something else about that audio: whole sentences with the
      words running together, recorded on other microphones in other rooms. These tests can't say which.

16. **Teaching the models to ignore real speech works (phase 5).** I re-trained each noise model (3 seeds) with
    the "none" answer again, but this time "none" meant a one-second piece of a different set of audiobooks
    (LibriSpeech train-clean-100: other speakers, other books), swapped in for a quarter of the training clips.

    | Model | Unfamiliar speech held to 10 false alarms/hour, quiet: before → after | Noisy: before → after |
    |---|---|---|
    | GRU | 75% → **92%** | 49% → **76%** |
    | LSTM | 72% → 91% | 46% → 72% |
    | CNN | 59% → 90% | 32% → 70% |

    - Every gain is clear: +17 to +30 points in quiet and +26 to +38 in noise, all intervals well above zero
      (GRU in quiet +17.3, 95% interval +15.1 to +19.6).
    - At the setting that gives 10 false alarms an hour on known words, unfamiliar speech now triggers 3–5 an
      hour in quiet instead of 68–79.
    - The cost: 0.4–0.6 points on clips, and on the known-word stream in noise the GRU and LSTM catch 5.6 and
      5.9 points fewer (the CNN −1.0, interval −13.8 to +11.8). In quiet the known-word cost is 0.3–2.1 points,
      within noise.
    - The CNN gains most and nearly catches up: 2.6 points behind the GRU in quiet (−6.4 to +1.2) and 5.9 in
      noise (−10.8 to −1.0).
    - Why this "none" worked when phase 3's didn't: phase 3 taught the models to ignore half-words and noise,
      which weren't causing the false alarms. This one teaches them to ignore the kind of sound that was.
    - Caveat: the training pieces and the test are both LibriSpeech (different speakers and books). Part of
      the gain may be the models learning what audiobook audio sounds like, so conversation or TV may not get
      the full benefit.

17. **A GRU that listens frame by frame is much cheaper, but not yet good enough (phase 6).** The models above
    re-read a whole second every tenth of a second. A one-directional GRU can instead carry its memory forward
    and answer after every 10 ms frame. That is roughly 17 times less arithmetic per decision (about 2.6 million
    multiply-adds against 44 million, counted from the parameters). Same noise and LibriSpeech training as phase 5, 3 seeds.
    - **First attempt failed:** trained on 2-second snippets holding one word each, it caught 10% of commands at
      10 false alarms an hour. Its memory drifted on a continuous stream because it had never heard one word
      follow another; resetting it every second or two recovered most of the loss.
    - **Second attempt,** trained on 6-second snippets with three words, audiobook pieces or silences in a row:
      50% caught in quiet and 19% in noise at 10 false alarms an hour, against 88% and 61% for the windowed GRU
      with the same training (−37.8 points, 95% interval −46.6 to −28.9, in quiet).
    - It almost never fires on unfamiliar speech (0.5 false alarms an hour at that setting), but mainly because
      it fires rarely at all: what holds it back is confusing similar known words.
    - Dropping the 0.3 s smoothing, which blurs its short answers, lifts it to 55% and 28%. That's still far
      behind. (This check was tuned on the test streams, so it is only a sensitivity check.)

18. **Real conversation is harder, and both earlier wins shrink there (phase 7).** I repeated the unfamiliar-speech
    test with 5.9 hours of real meetings (the 16 test meetings of the AMI corpus, headset microphones). Every
    command, sound-alike and cut-off word was removed; crosstalk, laughter and "yeah" stay in.
    - Meetings trigger more false alarms than audiobooks: 108–121 an hour in quiet at the setting that gives 10 on
      known words (audiobooks: 68–79).
    - The LibriSpeech "ignore speech" training still helps, but about half as much. With meetings held to 10 false
      alarms an hour, it lifts commands caught from 54% to 63% (GRU), 53% to 66% (LSTM) and 55% to 78% (CNN) in quiet,
      and by 14–19 points in noise (GRU +18.5, 95% interval +8.5 to +28.4). At the known-word setting, meetings
      still trigger 31–42 false alarms an hour, against 3–5 for audiobooks. Part of the audiobook gain was the
      models learning what audiobooks sound like.
    - The recurrent models' edge doesn't carry over. With noise training, the CNN and GRU tie on meetings (CNN −
      GRU +0.8 points in quiet, interval −15.3 to +16.9; −3.2 in noise, −8.3 to +2.0). After the "ignore speech"
      training, the CNN catches 78% against the GRU's 63% in quiet, with a wide interval (+15.0, −13.2 to +43.1).
      Finding 13's ranking flip is specific to audiobooks.
    - The frame-by-frame GRU catches 41% in quiet and 19% in noise; still behind.
    - Measurement note: meetings push the threshold to 0.93–0.97, where one step of the shared threshold grid moves
      the GRU's result by up to 20 points. That is why its three runs disagree (48–70%); the CNN's agree (76–81%).

Limits: phase 4 rules out unknown words as the cause of the CNN's LibriSpeech gap, but not which difference in the
recordings causes it. Phase 7 covers one kind of conversation (meetings with headset microphones); a TV or far-field
room audio could differ again. The "caught" numbers in 13 budget
only the unfamiliar-speech false alarms; a device would also have the known-word ones. At 1 false alarm per hour
each condition allows only about 7, so those numbers are coarse.

## Method

- **Data:** Speech Commands v0.02, 105,835 clips, 2,618 speakers, CC BY 4.0. Downloaded at runtime; never committed.
- **Split:** the official lists put each speaker in exactly one of train/val/test (verified: 0 of 250 test
  speakers in train). Full 30-epoch schedule, weights from the best validation epoch; test touched once.
- **Input:** 40-band log-mel, 10 ms hop, 101 frames; identical for every model we train.
- **Models:** bidirectional GRU/LSTM with attention pooling; a 3-block CNN; logistic regression baseline.
- **Evaluation:** accuracy with a speaker-level bootstrap 90% CI, macro F1, per-word recall, confusions,
  frame-shuffle ablation, a noise sweep (6 recordings x 20/10/5/0 dB, none seen in training), CPU latency,
  and a streaming test (commands caught vs false alarms per hour on continuous test-speaker audio, plus
  LibriSpeech sentences without commands as unfamiliar speech).
- **Weights:** safetensors + JSON config. No pickle anywhere.

## Run

See `CLAUDE.md`. `pytest -q` runs 19 unit tests in about 3 seconds.

## Data and license

LibriSpeech (Panayotov et al. 2015, CC BY 4.0) is used only as speech the models should ignore: dev-clean and
test-clean in the streaming test, train-clean-100 for the phase 5 training pieces. The AMI Meeting Corpus (Carletta
et al. 2005, CC BY 4.0; 16 test meetings, headset mix) is used only in the phase 7 conversation test. Both are
downloaded at runtime, sha256-checked and never committed.

Pete Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018, CC BY 4.0.
