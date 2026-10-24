"""Generate and execute notebooks/02_results.ipynb from results/*.json (no GPU, no data download needed).

  python notebooks/build_results.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Results: is an RNN enough?\n\nEvery number here is read from `results/*.json`, written by "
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
    md("## 7. Always listening: commands caught vs false alarms\n\nThe clip test hands the model one neatly centred "
       "word at a time. A device hears a continuous stream instead. Here every test clip is laid end to end with 0.5-2 s "
       "pauses over a held-out noise (cat, tap or pink noise; about 6.8 hours per condition). A 1 s window slides along "
       "every 0.1 s. Ten words are *commands* (yes, no, up, down, left, right, on, off, stop, go); the other 25 should be "
       "ignored. The device fires when a command's probability, averaged over the last three windows, passes a "
       "threshold, then waits 1 s. Any firing that doesn't name the command being said is a **false alarm**.\n\n"
       "Raising the threshold trades caught commands for fewer false alarms. For something that is always listening, "
       "even 10 false alarms an hour would be a nuisance, so the low end of the curve is what counts."),
    code("from kws import stream\n"
         "S = lambda r: json.loads((config.RESULTS / f'stream-{r}.json').read_text())\n"
         "fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)\n"
         "for ax, cond in zip(axes, ['quiet', 'noisy']):\n"
         "    for arch, c in zip(['gru', 'lstm', 'cnn'], ['#0969da', '#8250df', '#1a7f37']):\n"
         "        for noise, ls in ((0, '--'), (1, '-')):\n"
         "            cv = stream.curve(S(f'{arch}-official' + ('-noise' if noise else '')), cond)\n"
         "            cv = cv[cv.fa_per_hour > 0]\n"
         "            ax.plot(cv.fa_per_hour, cv.hit_rate, ls, color=c, label=f\"{arch}, {'noise-trained' if noise else 'clean-trained'}\")\n"
         "    for b in stream.BUDGETS:\n"
         "        ax.axvline(b, color='#999', lw=0.8, ls=':')\n"
         "    ax.set_xscale('log'); ax.set_xlabel('false alarms per hour (log scale)')\n"
         "    ax.set_title({'quiet': 'Speech 20 dB above the noise', 'noisy': 'Speech 5 dB above the noise'}[cond], loc='left', fontsize=10)\n"
         "axes[0].set_ylabel('share of commands caught'); axes[0].set_ylim(0, 1)\n"
         "axes[1].legend(fontsize=8, frameon=False, loc='lower right')\n"
         "plt.tight_layout(); plt.savefig(config.REPORTS / 'results_streaming.png', dpi=120); plt.show()"),
    md("Seed 42 shown; dotted lines mark 1 and 10 false alarms per hour. Averaged over the three seeds:"),
    code("stream.summary_table().round(3)"),
    md("**Reading:**\n\n- **97% on clips is not 97% on a stream.** Even the loosest setting misses 3-5% of "
       "commands in quiet, and it fires falsely 240-580 times an hour. Held to 10 false alarms an hour, the best models catch "
       "about 89% of commands in quiet and 66-69% in noise. Held to 1 an hour, about 64-72% in quiet.\n"
       "- **Most false alarms come from other words, not from the noise.** At usable thresholds there are almost none during "
       "the pauses. They happen while someone says a different, similar word: for the noise-trained GRU in quiet, "
       "most often 'left' heard in 'learn', 'stop' in 'dog', and 'off' in 'on' or 'up'.\n"
       "- **Here the CNN's lead is real for clean-trained models.** At 10 false alarms an hour it catches 5.5 points more "
       "than the GRU in quiet (CI 4.4-6.7) and 14.6 more in noise (CI 11.1-18.1), far more than its 0.4-point lead on "
       "clips. After noise training the gap closes: -0.8 points in quiet (CI -3.3 to +1.7) and +2.7 in noise "
       "(CI -6.6 to +11.9).\n"
       "- **Noise training helps even more here.** At 10 false alarms an hour in noise it adds 31 points for the GRU, 34 "
       "for the LSTM and 19 for the CNN, against 23, 29 and 10 on clips."),
    md("### Phase 3: training for the stream\n\nA natural fix: train on what the stream looks like. Each training clip "
       "becomes a 1 s window with the word anywhere in it, and a 36th answer, *none*, is trained on windows holding at "
       "most a fifth of a word, or only noise. The *stream-aware* rows in the table above are those models. Paired by "
       "seed against plain noise training:"),
    code("run_s = lambda a, s, sfx='-stream': R[f'official-{a}-official{sfx}' + ('' if s == 42 else f'-s{s}')]\n"
         "def hits(arch, suffix, cond, budget):\n"
         "    return np.array([stream.at_budget(stream.curve(S(f'{arch}-official{suffix}' + ('' if s == 42 else f'-s{s}')), cond), budget)['hit_rate']\n"
         "                     for s in seeds])\n"
         "pd.DataFrame([{'model': a, **{f'{c}, <= 10 FA/h (points)': paired(hits(a, '-stream', c, 10), hits(a, '-noise', c, 10))\n"
         "                              for c in ['quiet', 'noisy']},\n"
         "               'clip accuracy (points)': paired([run_s(a, s)['accuracy'] for s in seeds], [run(a, 1, s)['accuracy'] for s in seeds])}\n"
         "              for a in ['gru', 'lstm', 'cnn']])"),
    md("**Reading:** no gain. At 10 false alarms an hour stream-aware training catches between 0.8 points more and 5.1 fewer "
       "commands (only the GRU in quiet is clearly worse; the other intervals include zero) and costs 0.3-0.5 points on clips. It did cut "
       "false alarms at the loosest thresholds, but those settings are unusable anyway. The false alarms that remain at "
       "usable thresholds are similar-sounding words, and a *none* class doesn't help with those."),
    md("## 8. Unfamiliar speech\n\nIn the stream so far, every word was one of the 35 the models trained on. A real device "
       "hears mostly other words. So the same test runs on 7.2 hours of read audiobook speech (LibriSpeech dev-clean and "
       "test-clean, CC BY 4.0), keeping only sentences with no command and no sound-alike (*know*, *write*...). It is "
       "set to the same loudness over the same unseen noises: 8.6 hours of stream per condition. Every firing is a false alarm."),
    code("stream.oov_table().round(3)"),
    code("def caught_oov(arch, suffix, cond, s, budget=10):\n"
         "    name = f'{arch}-official{suffix}' + ('' if s == 42 else f'-s{s}')\n"
         "    w = stream.curve(S(name), cond)\n"
         "    o = stream.curve(json.loads((config.RESULTS / f'oov-{name}.json').read_text()), cond)\n"
         "    ok = o[o.fa_per_hour <= budget]\n"
         "    return float(w.loc[w.threshold == ok.threshold.min(), 'hit_rate'].iloc[0]) if len(ok) else 0.0\n"
         "pd.DataFrame([{'comparison': f'{a}{sa} minus {b}{sb}',\n"
         "               **{f'{c}: caught, unfamiliar speech <= 10 FA/h (points)':\n"
         "                  paired([caught_oov(a, sa, c, s) for s in seeds], [caught_oov(b, sb, c, s) for s in seeds]) for c in ['quiet', 'noisy']}}\n"
         "              for a, sa, b, sb in [('cnn', '-noise', 'gru', '-noise'), ('cnn', '-noise', 'lstm', '-noise'),\n"
         "                                   ('gru', '-stream', 'gru', '-noise')]])"),
    md("**Reading:**\n\n- At the threshold that held known words to 10 false alarms an hour, unfamiliar speech triggers "
       "48-113 an hour in quiet: 5 to 11 times more. The known-word stream badly understated the problem.\n"
       "- Held to 10 false alarms an hour on unfamiliar speech, the noise-trained GRU catches 75% of commands in quiet and the "
       "CNN only 59%. **The ranking flips:** the CNN, slightly ahead on known words, is 15-18 points behind the GRU "
       "here. The recurrent models are better at ignoring words they don't know.\n"
       "- The *none* class from phase 3 still doesn't help.\n"
       "- Caveat: LibriSpeech differs from Speech Commands in two ways at once, new words and a different recording "
       "(running sentences, other microphones and rooms). Section 9 separates them."),
    md("## 9. New words, same recordings\n\nTo tell unknown words apart from the change of recording, each noise model was "
       "re-trained (3 seeds) without 10 of the 25 non-command words: *bed, bird, dog, forward, house, marvin, seven, six, three, "
       "two*. Two streams are then built from the test clips: the other 25 words (with the commands), and the 10 held-out "
       "words alone. Both are recorded the same way, so only familiarity differs. The threshold is the one that keeps the "
       "first stream within 10 false alarms an hour."),
    code("from kws import evaluate\n"
         "test = evaluate.test_index('official')\n"
         "n_known = int((~test.word.isin(stream.COMMANDS) & ~test.word.isin(data.HOLDOUT_WORDS)).sum())\n"
         "n_new = int(test.word.isin(data.HOLDOUT_WORDS).sum())\n"
         "def ho(arch, s, prefix):\n"
         "    name = f'{arch}-official-ho' + ('' if s == 42 else f'-s{s}')\n"
         "    return json.loads((config.RESULTS / f'{prefix}-{name}.json').read_text())\n"
         "def per_word(arch, s, cond):\n"
         "    k, u = ho(arch, s, 'hoknown'), ho(arch, s, 'hounknown')\n"
         "    th = str(stream.at_budget(stream.curve(k, cond), 10)['threshold'])\n"
         "    fa = lambda p: sum(v['by_threshold'][th]['other_word'] for v in p['results'][cond].values())\n"
         "    return fa(k) / n_known, fa(u) / n_new, stream.caught_within(k, u, cond, 10)\n"
         "rows = []\n"
         "for cond in ['quiet', 'noisy']:\n"
         "    for a in ['gru', 'lstm', 'cnn']:\n"
         "        r = np.array([per_word(a, s, cond) for s in seeds]).mean(0)\n"
         "        rows.append({'condition': cond, 'model': a, 'false alarms per 100 trained non-command words': 100 * r[0],\n"
         "                     'per 100 held-out words': 100 * r[1], 'caught, held-out words <= 10 FA/h': r[2]})\n"
         "pd.DataFrame(rows).round(3)"),
    code("pd.DataFrame([{'comparison': f'{a} minus gru',\n"
         "               **{f'{c}: {lab} (points)': paired([per_word(a, s, c)[i] for s in seeds], [per_word('gru', s, c)[i] for s in seeds])\n"
         "                  for c in ['quiet', 'noisy'] for i, lab in [(1, 'FA per 100 held-out words'), (2, 'caught')]}}\n"
         "              for a in ['lstm', 'cnn']])"),
    md("**Reading:** unknown words are expensive for every model: about ten times as many of them set off a command as "
       "trained non-command words. But the CNN is no worse than the GRU on them: the intervals for *caught* (−9 to +26 points "
       "in quiet, −7 to +5 in noise) rule out the 15-18 point gap of section 8. So the CNN's trouble with LibriSpeech comes "
       "from how that audio sounds, not from the words being new. Which part (running speech, microphones, rooms) these "
       "tests can't say."),
    md("## 10. Teaching the models to ignore speech\n\nPhase 5 re-trains each noise model (3 seeds) with a *none* answer "
       "that means ordinary speech: for a quarter of the training clips, a 1 s piece of LibriSpeech train-clean-100 (other "
       "speakers and books than the test in section 8), set to the clip's loudness. Same comparison as section 8, before "
       "(`-noise`) and after (`-neg`), paired by seed."),
    code("rows = []\n"
         "for a in ['gru', 'lstm', 'cnn']:\n"
         "    row = {'model': a, 'clip accuracy (points)': paired([run_s(a, s, '-neg')['accuracy'] for s in seeds],\n"
         "                                                        [run(a, 1, s)['accuracy'] for s in seeds])}\n"
         "    for c in ['quiet', 'noisy']:\n"
         "        row[f'{c}: unfamiliar <= 10 FA/h, caught (points)'] = paired([caught_oov(a, '-neg', c, s) for s in seeds],\n"
         "                                                                     [caught_oov(a, '-noise', c, s) for s in seeds])\n"
         "        row[f'{c}: known words <= 10 FA/h, caught (points)'] = paired(hits(a, '-neg', c, 10), hits(a, '-noise', c, 10))\n"
         "    rows.append(row)\n"
         "pd.DataFrame(rows)"),
    code("pd.DataFrame([{'model': a, **{f'{c}: caught, unfamiliar <= 10 FA/h': np.mean([caught_oov(a, sfx, c, s) for s in seeds])\n"
         "                                for c in ['quiet', 'noisy']}, 'training': sfx}\n"
         "              for sfx in ['-noise', '-neg'] for a in ['gru', 'lstm', 'cnn']]).round(3)"),
    md("**Reading:** the biggest gain since noise training. With unfamiliar speech held to 10 false alarms an hour, the GRU "
       "goes from 75% to 92% of commands caught in quiet and the CNN from 59% to 90% (+17 to +38 points, all intervals well "
       "above zero). The price is about half a point on clips and, in noise, about 6 points on the known-word stream for "
       "the recurrent models. Phase 3's *none* (half-words, noise) didn't help because it targeted the wrong mistakes; "
       "this one targets the mistakes the models actually make. Caveat: training pieces and test are both LibriSpeech, so "
       "part of the gain may be learning what audiobooks sound like."),
    md("## 11. Real conversation\n\nPhase 7 repeats the unfamiliar-speech test with 5.9 h of meetings: the 16 test meetings of the "
       "AMI corpus (CC BY 4.0), headset mix, all speakers, with every command, sound-alike and cut-off word removed "
       "(0.5 s margin). Crosstalk, laughter and *yeah* stay in. Same layout, loudness and noise beds as section 8."),
    code("def caught_x(arch, suffix, cond, s, other, budget=10):\n"
         "    name = f'{arch}-official{suffix}' + ('' if s == 42 else f'-s{s}')\n"
         "    return stream.caught_within(S(name), json.loads((config.RESULTS / f'{other}-{name}.json').read_text()), cond, budget)\n"
         "rows = []\n"
         "for a in ['gru', 'lstm', 'cnn']:\n"
         "    for sfx in ['-noise', '-neg']:\n"
         "        rows.append({'model': a, 'training': sfx, **{f'{c}: caught, {o} <= 10 FA/h': np.mean([caught_x(a, sfx, c, s, o) for s in seeds])\n"
         "                                                     for c in ['quiet', 'noisy'] for o in ['oov', 'ami']}})\n"
         "pd.DataFrame(rows).round(3).rename(columns=lambda c: c.replace('oov', 'audiobooks').replace('ami', 'meetings'))"),
    code("pd.DataFrame([{'comparison': lab, **{f'{c} (points)': paired([caught_x(a, sa, c, s, 'ami') for s in seeds],\n"
         "                                                             [caught_x(b, sb, c, s, 'ami') for s in seeds]) for c in ['quiet', 'noisy']}}\n"
         "              for lab, a, sa, b, sb in [('gru: -neg minus -noise', 'gru', '-neg', 'gru', '-noise'),\n"
         "                                        ('lstm: -neg minus -noise', 'lstm', '-neg', 'lstm', '-noise'),\n"
         "                                        ('cnn: -neg minus -noise', 'cnn', '-neg', 'cnn', '-noise'),\n"
         "                                        ('-noise: cnn minus gru', 'cnn', '-noise', 'gru', '-noise'),\n"
         "                                        ('-neg: cnn minus gru', 'cnn', '-neg', 'gru', '-neg')]])"),
    md("**Reading:**\n\n- Meetings are harder than audiobooks: at the known-word 10/h setting they trigger 108-121 false alarms an "
       "hour in quiet (audiobooks 68-79).\n- The LibriSpeech *none* training still helps, but about half as much as on audiobooks "
       "(+9 to +23 points in quiet, +14 to +19 in noise), and meetings still trigger 31-42 false alarms an hour at the known-word "
       "setting (audiobooks: 3-5). Part of section 10's gain was learning what audiobooks sound like.\n"
       "- The ranking flip of section 8 doesn't hold: noise-trained CNN and GRU tie on meetings, and after the *none* training "
       "the CNN is ahead in quiet (wide interval).\n- The GRU's intervals are wide because meetings push the threshold to "
       "0.93-0.97, where one step of the shared threshold grid moves its result by up to 20 points (runs: 48-70%)."),
    md("## 12. A GRU that listens frame by frame\n\nPhase 6: a one-directional GRU (257k parameters) that carries its "
       "memory forward and answers after every 10 ms frame, instead of re-reading a full second every 0.1 s. That is roughly "
       "17 times less arithmetic per decision (about 2.6 M multiply-adds against 44 M). Same noise and LibriSpeech training "
       "as phase 5, scored with the same detector. v1 trained on 2 s snippets with one word; v2 on 6 s snippets of 3 items "
       "(words, LibriSpeech pieces, silences)."),
    code("def caught(name, cond, s, budget, kind='known'):\n"
         "    name = name + ('' if s == 42 else f'-s{s}')\n"
         "    w = S(name)\n"
         "    if kind == 'known':\n"
         "        return stream.at_budget(stream.curve(w, cond), budget)['hit_rate']\n"
         "    return stream.caught_within(w, json.loads((config.RESULTS / f'oov-{name}.json').read_text()), cond, budget)\n"
         "systems = [('windowed GRU, phase 5', 'gru-official-neg'), ('frame GRU v1', 'framegru-official'), ('frame GRU v2', 'framegru2-official')]\n"
         "pd.DataFrame([{'system': lab, **{f'{c}: {k} <= 10 FA/h': np.mean([caught(n, c, s, 10, k) for s in seeds])\n"
         "                                 for c in ['quiet', 'noisy'] for k in ['known', 'unfamiliar']}} for lab, n in systems]).round(3)"),
    code("pd.DataFrame([{'comparison': 'frame GRU v2 minus windowed GRU',\n"
         "               **{f'{c}: {k} (points)': paired([caught('framegru2-official', c, s, 10, k) for s in seeds],\n"
         "                                               [caught('gru-official-neg', c, s, 10, k) for s in seeds])\n"
         "                  for c in ['quiet', 'noisy'] for k in ['known', 'unfamiliar']}}])"),
    md("**Reading:**\n\n- v1 failed (10% caught in quiet). It had never heard one word follow another, and its memory drifted on a "
       "continuous stream; resetting it every 1-2 s recovered most of the loss (checked on a 3-minute sample).\n"
       "- v2 is much better but still far behind the windowed GRU: 50% against 88% of commands in quiet on the known-word "
       "stream, 19% against 61% in noise.\n"
       "- It hardly fires on unfamiliar speech, mainly because it fires rarely overall; confusions between known words "
       "hold it back.\n"
       "- Without the 0.3 s smoothing (which blurs its 0.25 s answers) it reaches 55% and 28%. That check was tuned on the "
       "test streams, so it is only a sensitivity check, and the conclusion stands: the cheap version costs a lot of accuracy here."),
    md("## 13. Where the GRU looks\n\nThe recurrent models end with an *attention* layer: a weight for each of the 101 "
       "time slices, saying how much it counts toward the answer. Here are four test clips from the noise-trained GRU "
       "(`python -m kws attention` draws this figure from the test cache)."),
    code("from IPython.display import Image\nImage(str(config.REPORTS / 'results_attention.png'))"),
    md("The weight sits on a 0.1-0.2 s stretch inside each word and never on the silence around it. Because the GRU "
       "reads in both directions, the state at that peak already summarises the whole word, so this shows where the "
       "model collects its evidence, not the only part it listens to."),
    md("## Caveats\n\n- Sections 1-5 use one run per model (seed 42); section 6 adds seeds 43 and 44. Three seeds is "
       "the minimum for an interval, and the t multiplier is large (4.3).\n- Streaming (section 7): all 35 words were in "
       "training, so the 'other words' are words the model knows; section 8 adds unfamiliar speech, section 9 unknown words and section 11 conversation. At 1 false "
       "alarm per hour, each condition allows only about 7, so those numbers are coarse.\n- The held-out pink noise is close in kind "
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
