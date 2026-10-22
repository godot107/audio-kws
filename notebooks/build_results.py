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
    md("## Caveats\n\n- One training run (one random seed) per model; the 90% ranges cover test-set sampling, not "
       "training randomness.\n- Validation accuracy was still creeping up at epoch 30, so all three small models "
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
