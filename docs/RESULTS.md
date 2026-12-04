# Results: zero-shot ASR baseline

Zero-shot `ai4bharat/indic-conformer-600m-multilingual` (no fine-tuning), RTX 4070 through
onnxruntime-gpu 1.22.0, run 2026-10-30. Lower is better. The per-run reports are under `runs/`, which
is not committed; rerun with `scripts/run_baseline.sh`.

**Caveat:** IndicConformer's training data is undisclosed and RESPIN is public, so the RESPIN numbers,
especially on the train subsets, may include overlap with what the model was trained on. Treat them as
optimistic.

## Overall WER %

| Set | Utterances | CTC | RNNT | RNNT − CTC (95% CI) |
|---|---|---|---|---|
| RESPIN test | 2,226 | 28.34 | 27.27 | −1.08 (−1.40 to −0.75) |
| RESPIN dev | 1,438 | 27.06 | 26.22 | −0.84 (−1.28 to −0.38) |
| OpenSLR-66 (read speech, not RESPIN) | 4,448 | 21.47 | 20.94 | −0.53 (−0.84 to −0.24) |

## By dialect (RNNT WER %)

| Set | D1 | D2 | D3 | D4 | Gap, max − min (95% CI) |
|---|---|---|---|---|---|
| Test | 22.01 | 30.29 | 27.42 | 29.42 | 8.28 (6.08–11.07) |
| Dev | 20.90 | 24.49 | 27.89 | 31.53 | 10.63 (7.46–13.83) |

Only "D1 is better than the rest" holds on both sets; the order of D2–D4 changes between dev and test.

## By noise condition (WER %)

Dialect-balanced subsets of the train splits, at most 2 utterances per speaker.

| Split | Utterances | CTC | RNNT | RNNT dialect gap |
|---|---|---|---|---|
| `train_small` | 3,529 | 35.40 | 34.52 | 10.36 |
| `train_seminoisy` | 3,902 | 35.58 | 34.79 | 7.45 |
| `train_noisy` | 3,875 | 42.48 | 41.57 | 10.37 |

These subsets differ from the test set in speakers and sentences, so do not compare them directly with
the test numbers. The `train_noisy` subset was scored before silent files were removed and includes 7
clips of digital silence. Across the full `train_noisy` split, `telugu-asr check-audio` rejects 207 of
73,390 clips as digital silence.

## By gender and domain (WER %)

| Grouping | CTC | RNNT | RNNT gap (95% CI) |
|---|---|---|---|
| RESPIN test: Female / Male | 27.13 / 29.50 | 26.04 / 28.44 | 2.39 (0.30–4.60) |
| RESPIN test: AGRI / BANK | 28.53 / 28.17 | 27.42 / 27.12 | 0.30 (0.04–2.21) |
| OpenSLR-66: Female / Male | 22.25 / 20.68 | 21.69 / 20.17 | 1.51 (0.08–4.83) |

## Word-boundary errors (RESPIN test, RNNT)

Share of word errors where the characters agree once spaces are removed:

| D1 | D2 | D3 | D4 | All |
|---|---|---|---|---|
| 11.5% | 22.9% | 18.0% | 24.3% | 19.7% |

Most of these come from the transcription convention (references detach case suffixes and spell
acronyms letter by letter) rather than misrecognition. They explain about half of the D1-vs-rest gap.

## Since measured

Fine-tuning and int8 edge models: see the [full report](REPORT.md).

## Not measured yet

Translation (E1–E8) and dialect ID have no results.
