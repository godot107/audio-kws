# TODO

## Done (2026-10-13)
- [x] Fetch/extract, index, official vs leaky split (speaker overlap verified), float16 log-mel caches
- [x] EDA notebook (`notebooks/01_eda.ipynb`) + figures
- [x] Bag-of-frames baseline: test accuracy 0.393 (chance 0.029)
- [x] Pipeline smoke on CPU: GRU on 8k clips x 4 epochs = 0.620 test; frame shuffle drops it to 0.130
- [x] AST reference smoke (300 clips, CPU): 0.963

## Phase 1: train (needs the reboot for the GPU)
- [ ] `train gru`, `train lstm`, `train cnn` on the official split; `eval` each
- [ ] `train gru --split leaky` and `train cnn --split leaky`; quantify the leak gap
- [ ] `ast` on the full test set (11,005 clips; GPU)
- [ ] `report` table; per-word recall and top confusions; plot attention weights over a few clips

## Phase 2: findings worth a second experiment
- [ ] Noise robustness is poor in the smoke run (even at 20 dB). Re-check on the full models; then train with
      noise augmentation using 3 of the 6 noise files and test on the other 3 (keeps the sweep honest)
- [ ] Streaming: run the GRU frame by frame (unidirectional) on a 10 s recording; false alarms per hour
- [ ] Fine-tune AST from the AudioSet checkpoint ourselves (#64) if the GPU budget allows

## Write-up
- [ ] Verify PRIOR_ART.md numbers against the papers
- [ ] README results + "is an RNN enough?" section, blog draft, textbook-kb review (deep learning / speech books)
- [ ] Push to GitHub as **private**; public after proofreading
