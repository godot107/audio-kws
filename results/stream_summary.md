# Streaming: commands caught vs false alarms per hour

10 commands, 1 s window every 0.1 s, 3-window average, 1.0 s refractory. Test speakers over held-out noise (cat, tap, pink), quiet = 20 dB, noisy = 5 dB. Mean of seeds 42, 43, 44.

| model | training | quiet: caught at <= 1 FA/h | quiet: caught at <= 10 FA/h | quiet: caught at 0.2 | quiet: FA/h at 0.2 | noisy: caught at <= 1 FA/h | noisy: caught at <= 10 FA/h | noisy: caught at 0.2 | noisy: FA/h at 0.2 |
|---|---|---|---|---|---|---|---|---|---|
| gru | clean | 0.375 | 0.800 | 0.950 | 580.317 | 0.158 | 0.355 | 0.753 | 771.504 |
| gru | noise | 0.672 | 0.896 | 0.971 | 510.532 | 0.383 | 0.663 | 0.914 | 514.646 |
| gru | stream-aware | 0.679 | 0.875 | 0.965 | 380.169 | 0.369 | 0.640 | 0.894 | 412.686 |
| lstm | clean | 0.433 | 0.758 | 0.950 | 569.886 | 0.113 | 0.315 | 0.732 | 654.314 |
| lstm | noise | 0.643 | 0.898 | 0.971 | 467.290 | 0.368 | 0.658 | 0.911 | 586.047 |
| lstm | stream-aware | 0.620 | 0.870 | 0.967 | 387.221 | 0.309 | 0.607 | 0.900 | 443.539 |
| cnn | clean | 0.620 | 0.855 | 0.957 | 243.537 | 0.246 | 0.501 | 0.818 | 327.573 |
| cnn | noise | 0.715 | 0.888 | 0.966 | 281.735 | 0.419 | 0.690 | 0.909 | 402.892 |
| cnn | stream-aware | 0.692 | 0.895 | 0.963 | 264.057 | 0.324 | 0.655 | 0.898 | 429.533 |
