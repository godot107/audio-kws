"""Generate and execute notebooks/01_eda.ipynb (python notebooks/build.py)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Speech Commands V2: EDA before any model\n\n105,835 one-second clips of 35 words from 2,618 speakers "
       "(CC BY 4.0, Warden 2018). Questions: is the task balanced, how many clips does one voice contribute "
       "(that's the leakage risk), what do the words look like as spectrograms, and how much does *time order* "
       "matter?"),
    code("import numpy as np, pandas as pd, matplotlib.pyplot as plt, soundfile as sf\n"
         "from kws import config, data, features\n"
         "df = pd.read_csv(config.FEATURES / 'index.csv')\n"
         "df.groupby('split').agg(clips=('path', 'size'), speakers=('speaker', 'nunique'))"),
    md("## Class balance\n\nThe 20 core words (digits, commands) have ~3,800 clips; the 15 auxiliary words "
       "(originally meant as 'unknown' fillers) ~2,000. Accuracy alone is fine here, but macro F1 is reported too."),
    code("ax = df['word'].value_counts().plot.bar(figsize=(11, 3), color='#4C72B0')\n"
         "ax.set_ylabel('clips'); ax.set_title('Clips per word'); plt.tight_layout()\n"
         "plt.savefig(config.REPORTS / 'eda_class_counts.png', dpi=120); plt.show()"),
    md("## Clips per speaker: why a random split leaks\n\nMost speakers record several words, many record the same "
       "word several times (`_nohash_0`, `_1`, ...). A random clip-level split puts the same voice, often the "
       "same word, in train and test. The official lists hash the speaker id, so each voice is in one split only."),
    code("per = df.groupby('speaker').size()\n"
         "print(per.describe().round(1).to_string())\n"
         "print('share of clips from speakers with >= 50 clips:', round(per[per >= 50].sum() / len(df), 3))\n"
         "ax = per.clip(upper=200).plot.hist(bins=50, figsize=(7, 3), color='#55A868')\n"
         "ax.set_xlabel('clips per speaker (capped at 200)'); plt.tight_layout()\n"
         "plt.savefig(config.REPORTS / 'eda_clips_per_speaker.png', dpi=120); plt.show()"),
    md("## Durations\n\nClips are nominally 1 s; shorter ones are zero-padded (centred) by `data.fit_length`."),
    code("rng = np.random.default_rng(0)\n"
         "sample = df.sample(3000, random_state=0)\n"
         "dur = np.array([sf.info(config.RAW / p).frames / config.SR for p in sample['path']])\n"
         "print(f'shorter than 1 s: {np.mean(dur < 1):.1%}; median of those: {np.median(dur[dur < 1]):.2f} s')"),
    md("## What the words look like\n\nLog-mel spectrograms (40 bands, 10 ms hop): the exact input every model gets. "
       "*three* / *tree* and *no* / *go* / *down* differ by short onsets; these are where errors should concentrate."),
    code("words = ['three', 'tree', 'no', 'go', 'down', 'learn']\n"
         "fig, axes = plt.subplots(1, len(words), figsize=(14, 2.6), sharey=True)\n"
         "for ax, w in zip(axes, words):\n"
         "    p = df[(df.word == w) & (df.split == 'train')]['path'].iloc[3]\n"
         "    ax.imshow(features.logmel(data.load_wav(p)[None])[0], origin='lower', aspect='auto', cmap='magma')\n"
         "    ax.set_title(w); ax.set_xlabel('frame')\n"
         "axes[0].set_ylabel('mel band'); plt.tight_layout()\n"
         "plt.savefig(config.REPORTS / 'eda_logmel_examples.png', dpi=120); plt.show()"),
    md("## Does time order matter?\n\nA logistic regression on per-band MFCC mean/std (no order at all) is the "
       "bag-of-frames baseline. If it were close to the sequence models, an RNN would be overkill."),
    code("import json\n"
         "r = json.loads((config.RESULTS / 'official-logreg-mfcc.json').read_text())\n"
         "print(f\"bag-of-frames accuracy {r['accuracy']:.3f}  (chance = {1/35:.3f})\")\n"
         "pd.DataFrame(r['top_confusions']).head(8)"),
    md("**Reading:** about 39% from summary statistics alone, far above chance (2.9%) but far below what "
       "published sequence models get (~94-98%). Order carries most of the signal, which is the case for an RNN."),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "01_eda.ipynb")
print("wrote", HERE / "01_eda.ipynb")
