# TODO

## Done (2026-10-13)
- [x] Fetch/extract, index, official vs leaky split (speaker overlap verified), float16 log-mel caches
- [x] EDA notebook (`notebooks/01_eda.ipynb`) + figures
- [x] Bag-of-frames baseline: test accuracy 0.393 (chance 0.029)
- [x] Pipeline smoke on CPU: GRU on 8k clips x 4 epochs = 0.620 test; frame shuffle drops it to 0.130
- [x] AST reference smoke (300 clips, CPU): 0.963

## Phase 1: train (done 2026-10-22 on the GPU, `scripts/train_all_gpu.sh`)
- [x] GRU / LSTM / CNN on the official split: 0.967 / 0.968 / 0.971 (CIs overlap)
- [x] Leaky split: GRU 0.965, CNN 0.964. No leak gap on this dataset
- [x] AST on the full test set: 0.980
- [x] Report table, per-word recall, top confusions (`notebooks/02_results.ipynb`)
- [x] Plot attention weights over a few clips (`python -m kws attention`, reports/results_attention.png)

## Phase 2: findings worth a second experiment
- [x] Noise training (3 files train, 3 held out; `scripts/phase2_gpu.sh`, 2026-10-23): 0 dB held-out GRU 0.63 -> 0.86,
      LSTM 0.57 -> 0.86, CNN 0.78 -> 0.88; clean cost 0.3-0.9 points
- [x] Streaming (`python -m kws stream`, 2026-10-23, ~15 min for 18 models): sliding 1 s window, 10 commands, ~6.8 h per
      condition. At <=10 FA/h: noise-trained ~89% caught quiet, 66-69% noisy; clean-trained CNN beats GRU by 5.5/14.6 pts,
      gap gone after noise training. FAs come from other words, not the noise
- [x] Phase 3 stream-aware training (`scripts/phase3_gpu.sh`, `--stream`, 2026-10-23, 3.1 h): off-centre windows + a 36th "none"
      class. No gain: at 10 FA/h +0.8 to -5.1 pts vs noise training (only GRU quiet -2.0 excludes 0), clip -0.3 to -0.5 pts.
      FAs at usable thresholds are similar-word confusions (left/learn, stop/dog, off/on/up), not partial words
- [x] Out-of-vocabulary stream (`fetch-librispeech`, `stream --oov`, 2026-10-23): LibriSpeech dev+test-clean sentences without
      commands/sound-alikes, 7.2 h speech. At the known-word 10 FA/h threshold: 48-113 FA/h. Held to 10 FA/h on it, noise-trained
      GRU 75% / LSTM 72% / CNN 59% caught (quiet); CNN -15.4 pts vs GRU (CI -19.8 to -11.0). Ranking flips; RNNs reject better
- [x] Phase 5 hard negatives (`--negatives`, LibriSpeech train-clean-100 1 s pieces as "none", 2026-10-23): unfamiliar speech
      held to 10 FA/h, caught GRU 75->92%, LSTM 72->91%, CNN 59->90% quiet; 49/46/32 -> 76/72/70% noisy (+17 to +38 pts).
      Cost: clip -0.4 to -0.6, known-word stream noisy -5.6/-5.9 (RNNs). Caveat: train negatives and test both LibriSpeech
- [x] Phase 7 conversation test (`fetch-ami`, `--kind meetings`, `scripts/phase7_gpu.sh`, 2026-10-24): AMI 16 test meetings,
      5.9 h speech. Meetings trigger 108-121 FA/h (audiobooks 68-79); LibriSpeech negatives help about half as much
      (caught 54->63 GRU, 53->66 LSTM, 55->78 CNN quiet; 31-42 FA/h left vs 3-5). CNN ties GRU on meetings: the RNN edge was audiobook-specific
- [ ] Finer threshold grid near 0.9-0.99 (one grid step moves the GRU by up to 20 pts on meetings); rescoring only
- [ ] Negatives from varied speech (AMI train meetings, podcasts) instead of audiobooks only
- [x] Phase 4 held-out words (`scripts/phase4_gpu.sh`, `--holdout`, 2026-10-23, 2.3 h): trained without 10 words, streamed them.
      Held-out words fire 3.4-5.6 per 100 vs 0.3-0.4 for trained non-commands (~10x), but CNN - GRU caught = +8.2 quiet
      (CI -9.4 to +25.8), -1.0 noisy (-6.6 to +4.6): CNN's LibriSpeech gap is the recording, not unknown words
- [ ] Which recording difference? (continuous speech vs mic/room: e.g. LibriSpeech words cut out by forced alignment)
- [x] Phase 6 frame-by-frame GRU (`framewise.py`, 2026-10-23): ~17x fewer MACs per decision. v1 (2 s one-word sequences)
      drifted on a stream, 10% caught at 10 FA/h. v2 (6 s, 3 items, `scripts/phase6b_gpu.sh`): 50% quiet / 19% noisy vs
      windowed GRU-neg 88% / 61% (-37.8, CI -46.6 to -28.9). No smoothing: 55% / 28% (test-tuned sensitivity check)
- [ ] FrameGRU v3 ideas: bigger hidden size, max-pooling/CTC-style loss instead of fixed 0.25 s frame targets, longer target
- [x] Fine-tune AST ourselves (#64), local on the 5060 Ti: `python -m kws ast-ft --seed N`
      (src/kws/ast_finetune.py, AudioSet start, 128-frame input with centre-cut position embeddings, 8 epochs, best val
      epoch kept). 2026-12-08, seeds 42/43/44: test 0.9707 / 0.9708 / 0.9704 (mean 0.971, macro F1 0.966), 35 min each.
      Ties the small CNN (0.971) and sits ~1 pt under the published checkpoint (0.980; ImageNet-only pretraining, longer schedule).
- [ ] AST follow-ups: ImageNet-only start (published recipe) and/or longer schedule; noise sweep + stream test on ast-ft

## Write-up
- [x] Verify PRIOR_ART.md numbers against the papers (2026-10-23): AST 98.1% is ImageNet-only, de Andrade V2-35 = 93.9%, KWT V2-35 = 97.5% (97.7% distilled)
- [x] README results + "is an RNN enough?" section
- [x] Blog draft (`blog.md`, 2026-10-23); proofread before going public
- [ ] textbook-kb review (deep learning / speech books)
- [x] Push to GitHub as **private**; public after proofreading
- [x] Seeds 42/43/44: CNN +0.4 points clean (CI 0.2-0.6) and +2-2.5 in noise over both RNNs; GRU = LSTM
