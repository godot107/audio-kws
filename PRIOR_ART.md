# Prior art (to beat, adopt, and go beyond)

Numbers checked against the papers on 2026-10-23 (arXiv PDFs; table and section given for each).

| Work | Model | Task | Reported test accuracy |
|---|---|---|---|
| Warden 2018, *Speech Commands* (arXiv 1804.03209), §7.1 Table 2 | TF tutorial CNN | 12 classes (10 words + unknown + silence), trained and tested on V2 | **88.2%** (V1: 85.4%) |
| de Andrade et al. 2018, *A neural attention model for speech command recognition* (arXiv 1808.08929), §4 | conv + bi-LSTM + attention, 80-band mel | V2, 35 words | **93.9% ± 0.2** (V2 20-cmd 94.5%, V2 12-cmd 96.9%) |
| Gong et al. 2021, *AST* (arXiv 2104.01778), Table 4 | Audio Spectrogram Transformer, 128-band log-mel, **ImageNet pretraining only** (AST-S) | V2, 35 classes | **98.11% ± 0.05**; with AudioSet pretraining too (AST-P) 97.88%, so AudioSet "unnecessary" here |
| Berg et al. 2021, *Keyword Transformer* (arXiv 2104.00769), Table 3 | ViT-style transformer on 40 MFCC | V2, 35 words | **97.53% ± 0.07** (KWT-2); 97.74% with knowledge distillation from an attention RNN. V2-12: 98.54 / 98.56% |
| Same table, KWT authors' re-run of Rybakov et al. 2020 | multi-head attention RNN (MHAtt-RNN) | V2, 35 words | **97.27% ± 0.02** (V2-12: 98.36%) |

Notes from the check:
- The `MIT/ast-finetuned-speech-commands-v2` model card reports 98.12% and doesn't name its pretraining. The number
  matches AST-S (ImageNet only). We measured 98.0% on the official test list.
- de Andrade calls Warden's 88.2% a "20-cmd baseline", but Warden's number is on the 12-class task.
- KWT's table loses its distillation marker in text extraction. The abstract's 98.6% / 97.7% match the second block
  of KWT rows, so the headline numbers are the distilled ones.
- Warden §7.2 also scores the V2 baseline on a 10-minute continuous stream (49.0% matched, 46.0% correct, 3.0% wrong,
  0.0% false positives): the dataset paper already argued that one-clip accuracy says little about a real device.

**Consensus:** official speaker-disjoint lists; 40-band log-mel or MFCC, 10 ms hop; SpecAugment + time shift; test
accuracy on V2-35 or V2-12. Transformers top the table, but an attention RNN is only about half a point behind
(97.3% vs 97.5-98.1% on V2-35). Our GRU (96.7%) and LSTM (96.8%) are smaller and trained more simply.

**Adopted:** official lists, 40-mel front end, attention pooling over RNN outputs (de Andrade), SpecAugment.

**Our angle (what the leaderboard skips):**
1. **Leak contrast:** the same models on a random clip-level split (same voices in train and test).
2. **Does the RNN use order?** Frame-shuffle ablation at test time, plus a bag-of-frames baseline (39%).
3. **Robustness:** accuracy at 20/10/5/0 dB with six real background recordings never seen in training.
4. **Cost of accuracy:** parameters, file size and single-thread CPU latency per clip, next to the 87M-parameter
   AST checkpoint (scored, not retrained).
5. **Uncertainty:** speaker-level bootstrap CIs, since clips from one voice are correlated.
6. **Streaming:** false alarms per hour on hours of continuous audio, including unfamiliar speech (LibriSpeech),
   held-out words and a frame-by-frame GRU. This extends Warden's 10-minute streaming check.
