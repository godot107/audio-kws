"""Generate and execute notebooks/02_results.ipynb from results/*.json (no GPU, no data download needed).

  python notebooks/build_results.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Phase 1 results: is an RNN enough?\n\nEvery number here is read from `results/*.json`, written by "
       "`python -m kws eval` after training on the GPU (`scripts/train_all_gpu.sh`). The test set is the official "
       "Speech Commands test list: 11,005 clips from 250 speakers who never appear in training."),
    code("import json, numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from kws import config\n"
         "R = {p.stem: json.loads(p.read_text()) for p in config.RESULTS.glob('*.json')}\n"
         "systems = ['official-logreg-mfcc', 'official-gru-official', 'official-lstm-official',\n"
         "           'official-cnn-official', 'official-ast-reference']\n"
         "rows = [{'system': R[s]['system'], 'accuracy': R[s]['accuracy'], 'ci90_low': R[s]['accuracy_ci90'][0],\n"
         "         'ci90_high': R[s]['accuracy_ci90'][1], 'macro_f1': R[s]['macro_f1'], 'params': R[s]['params'],\n"
         "         'cpu_ms_per_clip': R[s].get('cpu_latency_ms')} for s in systems]\n"
         "pd.DataFrame(rows).round(3)"),
    md("## 1. Accuracy against cost\n\nThe three small models we trained (GRU, LSTM, CNN) all land at about 97%. "
       "Their 90% ranges overlap, so none clearly beats the others. The published Audio Spectrogram Transformer (AST) "
       "gets 98%: one more point, for 150-300 times the parameters and 40-120 times the CPU time per clip."),
    code("fig, ax = plt.subplots(figsize=(7, 3.6))\n"
         "for s, c in zip(systems[1:], ['#0969da', '#8250df', '#1a7f37', '#bc4c00']):\n"
         "    r = R[s]; lo, hi = r['accuracy_ci90']\n"
         "    ax.errorbar(r['params'], r['accuracy'], yerr=[[r['accuracy'] - lo], [hi - r['accuracy']]], fmt='o',\n"
         "                color=c, capsize=4, ms=8, label=r['system'])\n"
         "ax.set_xscale('log'); ax.set_xlabel('parameters (log scale)'); ax.set_ylabel('test accuracy')\n"
         "ax.legend(frameon=False, loc='lower right')\n"
         "ax.set_title('Small models tie; the transformer buys about one point', loc='left'); plt.tight_layout()\n"
         "plt.savefig(config.REPORTS / 'results_accuracy_vs_params.png', dpi=120); plt.show()"),
    md("## 2. Do the models use time order?\n\nShuffle the 101 frames of every test clip (same frames, random "
       "order) and score again. A model that only counted which sounds occur would not notice. All three trained "
       "models fall from about 97% to 20-26%, below the 39% of a logistic regression that never sees order at all. "
       "So yes: they rely heavily on order."),
    code("sh = pd.DataFrame([{'system': R[s]['system'], 'clean': R[s]['accuracy'],\n"
         "                    'frames shuffled': R[s]['shuffled_frames_accuracy']} for s in systems[:4]])\n"
         "ax = sh.set_index('system').plot.barh(figsize=(7, 2.8), color=['#0969da', '#8c959f'])\n"
         "ax.set_xlabel('test accuracy'); ax.invert_yaxis(); plt.tight_layout()\n"
         "plt.savefig(config.REPORTS / 'results_frame_shuffle.png', dpi=120); plt.show()\n"
         "sh.round(3)"),
    md("## 3. Does a speaker leak inflate the score?\n\nThe `leaky` split shuffles clips at random, so the same "
       "voices appear in train and test. On many datasets this inflates the score a lot. Here it **doesn't**: the "
       "leaky models score the same as, or slightly below, the honest ones. The two test sets are different, so this "
       "isn't a paired comparison, but there is no sign of inflation. With 2,618 speakers and short single words, "
       "the models learn the words, not the voices."),
    code("pd.DataFrame([{'model': a, 'official (unseen voices)': R[f'official-{a}-official']['accuracy'],\n"
         "               'leaky (same voices)': R[f'leaky-{a}-leaky']['accuracy']} for a in ['gru', 'cnn']]).round(3)"),
    md("## 4. Background noise\n\nSix recordings shipped with the dataset (dishes, a cat, an exercise bike, pink "
       "noise, a running tap, white noise) are mixed into 2,000 test clips at falling signal-to-noise ratios. None "
       "was used in training. 0 dB means the noise is as loud as the speech. The CNN holds up much better than "
       "either recurrent model: 76% at 0 dB on average, against 57% for the GRU and 50% for the LSTM."),
    code("snrs = ['20', '10', '5', '0']\n"
         "fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)\n"
         "for ax, s in zip(axes, systems[1:4]):\n"
         "    for noise, v in R[s]['noise_sweep'].items():\n"
         "        ax.plot(snrs, [v[k] for k in snrs], marker='o', label=noise)\n"
         "    ax.axhline(R[s]['clean_subset_accuracy'], color='k', ls='--', lw=1)\n"
         "    ax.set_title(R[s]['system']); ax.set_xlabel('signal-to-noise (dB)')\n"
         "axes[0].set_ylabel('accuracy'); axes[-1].legend(fontsize=8, frameon=False); plt.tight_layout()\n"
         "plt.savefig(config.REPORTS / 'results_noise.png', dpi=120); plt.show()"),
    md("## 5. Which words are hard?\n\nThe same few pairs trip up every model, including the transformer: *tree* vs "
       "*three*, *forward* vs *four*, *learn* vs *left*. They share most of their sound and differ in a short "
       "onset or ending."),
    code("rec = pd.DataFrame({R[s]['system']: R[s]['per_word_recall'] for s in systems[1:]})\n"
         "rec.loc[rec.min(axis=1).sort_values().index[:8]].round(3)"),
    code("pd.concat([pd.DataFrame(R[s]['top_confusions'][:5]).assign(system=R[s]['system']) for s in systems[1:]])"
         ".pivot_table(index=['true', 'pred'], columns='system', values='n').fillna(0).astype(int)"),
    md("## 6. Phase 2: three seeds, and training with noise\n\nEvery model was trained three times (seeds 42, 43, 44), "
       "both as before and with background noise mixed into 80% of training clips (0-20 dB). Training used only three "
       "recordings: dishes, an exercise bike and white noise. The other three (a cat, a running tap, pink noise) "
       "stay unseen, so the robustness test is still honest. Differences are paired by seed, with a 95% t interval "
       "over the three seeds."),
    code("from kws import data\n"
         "T = 4.303                                   # t(0.975, df=2)\n"
         "def run(arch, noise, seed):\n"
         "    n = f'{arch}-official' + ('-noise' if noise else '') + ('' if seed == 42 else f'-s{seed}')\n"
         "    return R[f'official-{n}']\n"
         "at0 = lambda r, names: np.mean([r['noise_sweep'][k]['0'] for k in names])\n"
         "seeds = [42, 43, 44]\n"
         "def paired(a, b):\n"
         "    d = np.subtract(a, b); h = T * d.std(ddof=1) / np.sqrt(len(d))\n"
         "    return f'{100 * d.mean():+.1f} ({100 * (d.mean() - h):+.1f} to {100 * (d.mean() + h):+.1f})'\n"
         "rows = []\n"
         "for arch in ['gru', 'lstm', 'cnn']:\n"
         "    c = [run(arch, 0, s) for s in seeds]; n = [run(arch, 1, s) for s in seeds]\n"
         "    ca, na = [r['accuracy'] for r in c], [r['accuracy'] for r in n]\n"
         "    ch, nh = [at0(r, data.HELDOUT_NOISES) for r in c], [at0(r, data.HELDOUT_NOISES) for r in n]\n"
         "    rows.append({'model': arch, 'clean acc': np.mean(ca), 'clean acc, noise-trained': np.mean(na),\n"
         "                 'cost on clean (points)': paired(na, ca), '0 dB unseen noise': np.mean(ch),\n"
         "                 '0 dB unseen noise, noise-trained': np.mean(nh), 'gain (points)': paired(nh, ch)})\n"
         "pd.DataFrame(rows).round(3)"),
    md("**Reading:** noise training is the big lever. At 0 dB on recordings it never heard, the GRU goes from 63% to "
       "86% and the LSTM from 57% to 86%; the CNN, already the most robust, from 78% to 88%. The price on clean "
       "audio is small: about 0.4 points for the recurrent models and 0.9 for the CNN."),
    code("fig, ax = plt.subplots(figsize=(7, 3.4))\n"
         "snrs = ['20', '10', '5', '0']\n"
         "for arch, c in zip(['gru', 'lstm', 'cnn'], ['#0969da', '#8250df', '#1a7f37']):\n"
         "    for noise, ls in ((0, '--'), (1, '-')):\n"
         "        ys = [np.mean([np.mean([run(arch, noise, s)['noise_sweep'][k][q] for k in data.HELDOUT_NOISES])\n"
         "                       for s in seeds]) for q in snrs]\n"
         "        ax.plot(snrs, ys, ls, color=c, marker='o', label=f\"{arch}, {'noise-trained' if noise else 'clean-trained'}\")\n"
         "ax.set_xlabel('signal-to-noise (dB), 3 unseen recordings'); ax.set_ylabel('accuracy')\n"
         "ax.legend(fontsize=8, frameon=False, ncol=2)\n"
         "ax.set_title('Training with noise closes most of the gap', loc='left'); plt.tight_layout()\n"
         "plt.savefig(config.REPORTS / 'results_noise_training.png', dpi=120); plt.show()"),
    md("### Is the tie between models real?\n\nWith three seeds, the run-to-run spread on clean audio is only about "
       "0.1 points, so smaller differences become visible. Pairing by seed (the same test clips each time):"),
    code("pd.DataFrame([{'comparison': f'{a} minus {b}',\n"
         "               'clean accuracy (points)': paired([run(a, 0, s)['accuracy'] for s in seeds], [run(b, 0, s)['accuracy'] for s in seeds]),\n"
         "               '0 dB unseen noise, noise-trained (points)': paired([at0(run(a, 1, s), data.HELDOUT_NOISES) for s in seeds],\n"
         "                                                                  [at0(run(b, 1, s), data.HELDOUT_NOISES) for s in seeds])}\n"
         "              for a, b in [('cnn', 'gru'), ('cnn', 'lstm'), ('lstm', 'gru')]])"),
    md("**Reading:** the CNN is ahead of both recurrent models by about 0.4 points on clean audio and 2-2.5 points in "
       "loud unseen noise, consistently across seeds. GRU and LSTM are indistinguishable. These intervals cover "
       "training randomness only: all runs share one test set, so test-set sampling (the ±0.7-point 90% range in "
       "section 1) applies on top."),
    md("## Caveats\n\n- Sections 1-5 use one run per model (seed 42); section 6 adds seeds 43 and 44. Three seeds is "
       "the minimum for an interval, and the t multiplier is large (4.3).\n- The held-out pink noise is close in kind "
       "to the white noise used in training. The cat and the tap are the tougher test, and they gained too (cat 59% "
       "to 80%, tap 56% to 87% for the GRU).\n- Validation accuracy was still creeping up at epoch 30, so all three small models "
       "might gain a little from a longer schedule.\n- CPU latency is a median over 200 single-clip passes on one "
       "thread. The GRU measured about 3 times slower than the LSTM in three repeats despite fewer parameters, "
       "most likely because PyTorch's CPU LSTM kernel is better optimised. Treat latency as a property of this "
       "software stack, not of the architecture.\n- The AST was fine-tuned by its authors on this dataset's "
       "training split; we only score it."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "02_results.ipynb")
print("wrote", HERE / "02_results.ipynb")
