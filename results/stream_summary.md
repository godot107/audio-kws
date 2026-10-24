# Streaming: commands caught vs false alarms per hour

10 commands, 1 s window every 0.1 s, 3-window average, 1.0 s refractory. Test speakers over held-out noise (cat, tap, pink), quiet = 20 dB, noisy = 5 dB. Mean of seeds 42, 43, 44.

| model | training | quiet: caught at <= 1 FA/h | quiet: caught at <= 10 FA/h | quiet: caught at 0.2 | quiet: FA/h at 0.2 | noisy: caught at <= 1 FA/h | noisy: caught at <= 10 FA/h | noisy: caught at 0.2 | noisy: FA/h at 0.2 |
|---|---|---|---|---|---|---|---|---|---|
| gru | clean | 0.375 | 0.800 | 0.950 | 580.317 | 0.158 | 0.355 | 0.753 | 771.504 |
| gru | noise | 0.672 | 0.896 | 0.971 | 510.532 | 0.383 | 0.663 | 0.914 | 514.646 |
| gru | stream-aware | 0.679 | 0.875 | 0.965 | 380.169 | 0.369 | 0.640 | 0.894 | 412.686 |
| gru | noise + LibriSpeech negatives | 0.607 | 0.880 | 0.965 | 275.320 | 0.266 | 0.608 | 0.886 | 275.026 |
| lstm | clean | 0.433 | 0.758 | 0.950 | 569.886 | 0.113 | 0.315 | 0.732 | 654.314 |
| lstm | noise | 0.643 | 0.898 | 0.971 | 467.290 | 0.368 | 0.658 | 0.911 | 586.047 |
| lstm | stream-aware | 0.620 | 0.870 | 0.967 | 387.221 | 0.309 | 0.607 | 0.900 | 443.539 |
| lstm | noise + LibriSpeech negatives | 0.559 | 0.877 | 0.963 | 299.071 | 0.326 | 0.599 | 0.887 | 312.490 |
| cnn | clean | 0.620 | 0.855 | 0.957 | 243.537 | 0.246 | 0.501 | 0.818 | 327.573 |
| cnn | noise | 0.715 | 0.888 | 0.966 | 281.735 | 0.419 | 0.690 | 0.909 | 402.892 |
| cnn | stream-aware | 0.692 | 0.895 | 0.963 | 264.057 | 0.324 | 0.655 | 0.898 | 429.533 |
| cnn | noise + LibriSpeech negatives | 0.671 | 0.884 | 0.961 | 218.953 | 0.443 | 0.680 | 0.882 | 299.659 |
| framegru | v1: one word per 2 s sequence | 0.026 | 0.098 | 0.180 | 14.985 | 0.013 | 0.039 | 0.039 | 4.065 |
| framegru | v2: 3 items per 6 s sequence | 0.126 | 0.502 | 0.857 | 51.469 | 0.053 | 0.190 | 0.677 | 56.416 |

## Unfamiliar speech (LibriSpeech sentences without commands)

False alarms per hour on 7.2 h of read speech the models never trained on, and commands caught when the threshold must keep that under 10 an hour.

| model | training | quiet: unfamiliar FA/h at the known-word 10/h setting | quiet: caught with unfamiliar held to 10/h | noisy: unfamiliar FA/h at the known-word 10/h setting | noisy: caught with unfamiliar held to 10/h |
|---|---|---|---|---|---|
| gru | clean | 83.999 | 0.492 | 27.208 | 0.208 |
| gru | noise | 67.962 | 0.747 | 34.214 | 0.491 |
| gru | stream-aware | 53.910 | 0.738 | 34.643 | 0.475 |
| gru | noise + LibriSpeech negatives | 2.997 | 0.920 | 1.829 | 0.757 |
| lstm | clean | 47.527 | 0.433 | 16.231 | 0.233 |
| lstm | noise | 72.010 | 0.723 | 38.769 | 0.463 |
| lstm | stream-aware | 62.824 | 0.678 | 33.163 | 0.445 |
| lstm | noise + LibriSpeech negatives | 4.360 | 0.905 | 2.958 | 0.718 |
| cnn | clean | 96.493 | 0.499 | 70.959 | 0.184 |
| cnn | noise | 78.744 | 0.593 | 66.327 | 0.315 |
| cnn | stream-aware | 112.569 | 0.544 | 68.740 | 0.288 |
| cnn | noise + LibriSpeech negatives | 4.710 | 0.895 | 6.500 | 0.698 |
| framegru | v1: one word per 2 s sequence | 0.000 | 0.180 | 0.039 | 0.039 |
| framegru | v2: 3 items per 6 s sequence | 0.467 | 0.857 | 0.662 | 0.677 |

## Meetings (AMI conversation, headset mix)

False alarms per hour on 5.9 h of meeting speech (16 AMI test meetings) with every command, sound-alike and cut-off word removed, and commands caught when the threshold must keep that under 10 an hour.

| model | training | quiet: unfamiliar FA/h at the known-word 10/h setting | quiet: caught with unfamiliar held to 10/h | noisy: unfamiliar FA/h at the known-word 10/h setting | noisy: caught with unfamiliar held to 10/h |
|---|---|---|---|---|---|
| gru | noise | 117.870 | 0.539 | 52.907 | 0.328 |
| gru | noise + LibriSpeech negatives | 41.454 | 0.625 | 15.348 | 0.513 |
| lstm | noise | 120.977 | 0.534 | 54.901 | 0.297 |
| lstm | noise + LibriSpeech negatives | 39.877 | 0.659 | 20.820 | 0.438 |
| cnn | noise | 107.855 | 0.547 | 78.410 | 0.296 |
| cnn | noise + LibriSpeech negatives | 30.604 | 0.775 | 29.630 | 0.484 |
| framegru | v2: 3 items per 6 s sequence | 9.691 | 0.405 | 5.193 | 0.190 |

## Held-out words (same recordings, words never trained on)

Models trained without bed, bird, dog, forward, house, marvin, seven, six, three, two. Known-word stream = test clips of the other 25 words; unfamiliar = test clips of the 10 held-out words.

| model | training | quiet: unfamiliar FA/h at the known-word 10/h setting | quiet: caught with unfamiliar held to 10/h | noisy: unfamiliar FA/h at the known-word 10/h setting | noisy: caught with unfamiliar held to 10/h |
|---|---|---|---|---|---|
| gru | noise, 10 words held out | 65.013 | 0.673 | 29.130 | 0.525 |
| lstm | noise, 10 words held out | 89.706 | 0.483 | 38.583 | 0.445 |
| cnn | noise, 10 words held out | 54.595 | 0.754 | 35.882 | 0.515 |
