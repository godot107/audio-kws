# Prior art (to beat, adopt, and go beyond)

Numbers are as recalled from the papers; **verify each against the source before quoting in the blog**.

| Work | Model | Task | Reported accuracy |
|---|---|---|---|
| Warden 2018, *Speech Commands* (arXiv 1804.03209) | small CNN (TF tutorial) | V2, 12-class | ~88% |
| de Andrade et al. 2018, *A neural attention model for speech command recognition* (arXiv 1808.08929) | conv + bi-LSTM + attention | V2, 35-word | ~94% |
| Gong et al. 2021, *AST* (arXiv 2104.01778) | Audio Spectrogram Transformer, ImageNet+AudioSet pretrain | V2, 35-word | ~98.1% |
| Berg et al. 2021, *Keyword Transformer* (arXiv 2104.00769) | ViT on MFCC | V2, 35-word | ~97–98% |

**Consensus:** official speaker-disjoint lists; 40-band log-mel / MFCC, 10 ms hop; SpecAugment + time shift;
report test accuracy on V2-35 or V2-12. CNNs/transformers sit at the top, RNNs a few points behind.

**Adopted:** official lists, 40-mel front end, attention pooling over RNN outputs (de Andrade), SpecAugment.

**Our angle (what the leaderboard skips):**
1. **Leak contrast:** the same models on a random clip-level split (same voices in train and test).
2. **Does the RNN use order?** Frame-shuffle ablation at test time, plus a bag-of-frames baseline (39%).
3. **Robustness:** accuracy at 20/10/5/0 dB with six real background recordings never seen in training.
4. **Cost of accuracy:** parameters, file size and single-thread CPU latency per clip, next to the 87M-parameter
   AST checkpoint (`MIT/ast-finetuned-speech-commands-v2`, scored, not retrained).
5. **Uncertainty:** speaker-level bootstrap CIs, since clips from one voice are correlated.
