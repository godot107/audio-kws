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
- [ ] Plot attention weights over a few clips

## Phase 2: findings worth a second experiment
- [ ] Noise: at 0 dB the CNN keeps 0.76, GRU 0.57, LSTM 0.50 (no noise in training). Next: train with
      noise augmentation using 3 of the 6 noise files and test on the other 3 (keeps the sweep honest)
- [ ] Streaming: run the GRU frame by frame (unidirectional) on a 10 s recording; false alarms per hour
- [ ] Fine-tune AST from the AudioSet checkpoint ourselves (#64) if the GPU budget allows

## Write-up
- [ ] Verify PRIOR_ART.md numbers against the papers
- [ ] README results + "is an RNN enough?" section, blog draft, textbook-kb review (deep learning / speech books)
- [x] Push to GitHub as **private**; public after proofreading
- [ ] Seeds: 3 runs per model would turn the tie into a measured tie
