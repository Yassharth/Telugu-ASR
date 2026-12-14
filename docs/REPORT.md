# Telugu ASR on RESPIN: fine-tuning, a Hindi replication, and an edge model

**Full report, 2026-12-04.** M.Tech project *Edge-ASR-Telugu* (Woxsen University).

All experiments ran on one RTX 4070 (12 GB) between 2026-11-25 and 2026-12-03. This report brings the study
together. The running log, with every rule, contrast and caveat, is [ABLATION_RESULTS.md](ABLATION_RESULTS.md);
the design is [ABLATION.md](ABLATION.md) and the edge pipeline is [EDGE.md](EDGE.md).

Every number comes from the study's own outputs under `runs/` (not committed), via `telugu-asr ablation analyze`
and `tools/edge_eval.py compare`. The figures are drawn by `tools/report_figures.py`. WER is in percent, and lower
is better. Intervals are 95% paired speaker-bootstrap intervals.

## Contents

1. [Summary](#summary)
2. [Questions](#1-questions)
3. [Data](#2-data)
4. [Method](#3-method)
5. [Results](#4-results)
   - [Zero-shot starting point](#41-zero-shot-starting-point)
   - [Telugu: data, steps and learning rate](#42-telugu-data-steps-and-learning-rate)
   - [Hindi replication](#43-hindi-replication)
   - [Seeds and speakers](#44-uncertainty-seeds-and-speakers)
   - [**Edge models**](#45-edge-models-ctc-only-int8)
   - [Speech translation on the edge](#46-speech-translation-on-the-edge)
6. [Discussion](#5-discussion)
7. [Limitations](#6-limitations)
8. [Reproducing](#7-reproducing)
9. [Next steps](#8-next-steps)

## Summary

**The edge model against the off-the-shelf and the best fine-tuned model:**

| WER (%) | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| Off-the-shelf IndicConformer (RNNT, as published) | 27.34 | 26.29 | 10.05 | 10.67 |
| Best fine-tuned IndicConformer (RNNT) | 24.12 | 23.04 | 10.73 | 10.65 |
| **Edge release** (CTC only, int8, 186 MB, sherpa-onnx) | **25.91** | **24.89** | **11.39** | **11.71** |
| **Edge − off-the-shelf** | **−1.43** (−2.61 … −0.24) | **−1.40** (−1.95 … −0.78) | **+1.34** (+0.79 … +1.92) | **+1.04** (+0.69 … +1.35) |
| **Edge − best fine-tuned** | **+1.79** (+0.54 … +3.02) | **+1.85** (+1.23 … +2.50) | +0.66 (−0.17 … +1.47) | **+1.06** (+0.55 … +1.57) |

1. **The Telugu edge model beats the model it came from.** At 186 MB it is 1.4 points better than the published
   checkpoint on both slices. It keeps about 44% of the 3.2 points that the best fine-tuned model gains, and
   trails that model by 1.8.
2. **The Hindi edge model costs about one point.** No fine-tune beat the published Hindi checkpoint, so the
   release is that checkpoint's own CTC head. It is 1.0–1.3 points behind the published RNNT decoder.
3. **Going to the edge costs the decoder, not the compression.** In both languages, switching from the RNNT
   decoder to the CTC head costs about 1 point. ONNX export, int8 and sherpa-onnx add 0.5 or less together. Both
   models run about 50× faster than real time on a desktop CPU.
4. **Fine-tuning can break the CTC head.** Every Telugu fine-tune at lr 1e-4, and every one at 10,000 steps, left
   the CTC head worse than the untouched model's, even where the RNNT decoder improved. The best RNNT model would
   have made a poor edge model (29.08 CTC dev WER, against 24.53 for the release).
5. **Fine-tuning IndicConformer-te on RESPIN buys about 3.2 points, and it is limited by data, not steps.** Four
   times the training steps never helped, at three learning rates. Whisper-small behaves the other way: it is
   step-limited. Its best run is level with IndicConformer's best (24.7 against 24.1 on test), after 8× the
   training time.
6. **The learning rate mattered more than the amount of data.** At lr 1e-5, 4 h of Telugu already buys 2.6 of the
   3.2 points, and more data adds nothing at that rate. The finding that "a little data hurts" at lr 1e-4 was the
   learning rate.
7. **Hindi replicates 17 of the 26 Telugu predictions.** All five Whisper predictions replicate; 12 of 21 for
   IndicConformer. RESPIN fine-tuning never beats the Hindi checkpoint, at any learning rate, data size or step
   budget tried.
8. **Seed noise is as large as many effects.** Three seeds of the best Telugu arm span 0.84 points on dev. The
   reported best run is the luckiest of the three.
9. **The edge model carries a whole speech-translation pipeline** (added 2026-12-13). With an int8 IndicTrans2-Dist
   behind it, Telugu speech becomes English and Hindi text at 55.6 and 41.8 chrF++ on FLEURS test. That is within
   1.2 points of the full-size cascade ([4.6](#46-speech-translation-on-the-edge)).

![Edge model vs fine-tuned vs off-the-shelf](figures/edge_vs_shelf_vs_finetuned.png)

## 1. Questions

The project builds offline, edge-deployable Telugu speech recognition that must work across all four RESPIN
dialects ([README](../README.md)). Its recogniser is AI4Bharat's IndicConformer. Three questions:

1. **How much does fine-tuning on RESPIN help, and what limits it, data or training steps?** Asked of two
   architectures: IndicConformer (a Conformer RNNT-CTC hybrid trained on Indian languages) and Whisper-small (a
   multilingual encoder-decoder with weak Telugu).
2. **Do the answers hold in a second language?** The same study, repeated on RESPIN Hindi.
3. **What does an edge model cost?** A CTC-only, int8 model is small and fast. How much accuracy does it give up
   against the off-the-shelf model and the best fine-tuned one?

## 2. Data

RESPIN-S1.0 (IISc SPIRE): speech in the agriculture and banking domains, labelled by dialect.

| | Telugu | Hindi |
|---|---|---|
| Dialects | 4 (D1–D4) | 5 (D1–D5) |
| Training pool (`train_small`, after `check-audio`) | 155.89 h, 95,280 clips, 1,848 speakers | 128.47 h, 85,800 clips |
| Rungs (nested, dialect-balanced) | 4 h · 16 h · 64 h · full | 4 h · 16 h · 64 h · full |
| Test slice (frozen) | 478 clips, ≤ 3 per speaker, all 160 test speakers | 601 clips, all 201 test speakers |
| Sealed test clips | 1,748 | 1,687 |
| Dev slice | all 1,438 dev clips, 80 speakers | all 1,539 dev clips, 100 speakers |

- **The seal.** No fine-tuned model has been decoded on the sealed test clips. They are kept for a final,
  pre-registered choice of configuration.
- **Pinned slices.** Each slice is pinned by a sha256 of its sorted clip ids. The tools refuse a slice that does
  not match, and analysis rejects an arm decoded on a different one.
- **Speakers.** Dev speakers are shared with neither train nor test.
- **Levels vs contrasts.** Levels differ between slices: Telugu dev WERs run 1–7 points below test, while Hindi
  is about level. Compare contrasts across slices, not levels.
- **Scoring.** WER on normalised text; Hindi scoring folds Devanagari digits to ASCII.
- **Word boundaries.** About 20% of the zero-shot model's Telugu word errors are word-boundary errors: the
  characters agree once spaces are removed ([RESULTS.md](RESULTS.md)). Most come from RESPIN's transcription
  convention, which detaches case suffixes.

## 3. Method

### 3.1 Models

| Track | Checkpoint | Decoding | Software |
|---|---|---|---|
| M | `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large` (Telugu) and `…_hi_…` (Hindi): a Conformer encoder with an RNNT decoder and an auxiliary CTC head | RNNT, greedy | AI4Bharat's NeMo fork (NeMo 1.23) in WSL2 |
| V | `openai/whisper-small` (244M), language forced | greedy, 1 beam | Hugging Face Transformers |

### 3.2 A compute-matched data ladder

Every data arm trains exactly **2,500 optimizer steps at effective batch 16** ("S"). The `_long` arms train
**10,000 steps** ("4× S"). Matching compute means small rungs see their clips many times:

| Rung | Passes at 2,500 steps | Passes at 10,000 steps |
|---|---|---|
| 4 h | ~17 | ~69 |
| 16 h | ~4 | ~17 |
| 64 h | ~1 | ~4 |
| full | 0.42 | 1.7 |

So the 4/16/64 h curve is a fixed-compute curve, not a pure data-scaling law. Comparing S with 4× S at the same
rung asks whether that rung is **data-limited** (more steps do not help) or **step-limited** (they do).

| | Track M (IndicConformer) | Track V (Whisper-small) |
|---|---|---|
| Learning rate | 1e-4, cosine, 250 warm-up steps, decaying to 1e-6 | 1e-5, 250 warm-up steps, then linear decay |
| Batch | micro-batch 8 × 2 accumulation; gradient clip 1.0 | effective 16 |
| Precision | bf16; RNNT loss in fp32 | bf16 |
| Loss | hybrid RNNT + CTC, CTC weight 0.3 | cross-entropy |
| Time per arm | at 2,500 steps: 14–15 min (4 h, 16 h), 19–35 min (64 h, full), 13.5 min (Hindi) | 39–41 min (S); 154–163 min (4× S) |

There is no checkpoint selection: each arm's final weights are the arm, and nothing is tuned on either slice.

**Follow-ups**, each pre-registered before its arms trained:
- **Learning rate:** Telugu at lr 3e-5 (4 h and 16 h) and at lr 1e-5 (all four rungs), each at S and 4× S.
- **Seeds:** seeds 14 and 15 of the Telugu 64 h and full arms at lr 1e-4 (the grid used seed 13).
- **Hindi:** the whole ladder at lr 1e-4 and at lr 1e-5.

In total, 52 fine-tuning runs:

| Language | Track M | Track V |
|---|---|---|
| Telugu | 24 | 6 |
| Hindi | 16 | 6 |

### 3.3 Pre-registration and statistics

- **Rules.** Each claim was written as a dated rule in the config before the arms it reads were trained: Telugu
  M1–M26, M5b and V1–V6; Hindi HM1–HM27 and HV1–HV7. That makes 65 rules, whose verdicts the analysis computes.
  Some rule blocks, such as the learning-rate follow-ups, were added after earlier results, but always before
  the arms they read had trained. No threshold was changed after results were seen.
- **Verdicts.**
  - Most rules state a direction: **PASS** when the 95% interval of the paired contrast lies on the predicted
    side of zero, **FAIL** when it lies on the other side, **INCONCLUSIVE** otherwise.
  - Rules that ask whether a rung is data- or step-limited read **STEP-LIMITED** when 4× the steps is measurably
    better, and **DATA-LIMITED** otherwise.
  - A few rules test a stated prediction or a margin instead (M4, M5, M5b, V3, M6).
- **Bootstrap.** 2,000 speaker-level draws, stratified by dialect, with seed 13. Every arm uses the same draws, so
  contrasts are paired. The intervals cover clip and speaker sampling, but not seed-to-seed variance (§4.4).
- **Replication.** Each Hindi rule names the Telugu result it replicates and the verdict that result predicts.
  The analysis reports whether the prediction held.

### 3.4 Edge pipeline

The IndicConformer encoder (~115M parameters) feeds both an RNNT decoder and a CTC head. The CTC head covers 22
languages × 256 tokens plus a blank. The edge release keeps only the encoder and one language's CTC head:

1. **Cut the CTC head** to one language's 257 outputs (`tools/export_ctc.py`). The result is an upstream-NeMo
   `EncDecCTCModelBPE`. A parity check confirms its log-probs equal the hybrid's CTC branch, and that its
   transcripts are identical.
2. **Export to ONNX** with sherpa-onnx metadata, and quantise the MatMul weights dynamically to int8
   (`tools/ctc_onnx.py`).
3. **Run** with onnxruntime and NeMo-identical numpy features, or with sherpa-onnx, which computes its own
   features.

Two rules were fixed in [EDGE.md](EDGE.md) on 2026-12-03, before any CTC result was read:
- **Which arm ships:** the Track M arm, zero-shot included, with the lowest CTC WER on the dev slice. The test
  slice was decoded only after that choice.
- **What is compared:** the edge model against the off-the-shelf model and the best fine-tuned model, with the
  gap split into steps.

## 4. Results

### 4.1 Zero-shot starting point

| Model | Test slice | Dev slice |
|---|---|---|
| IndicConformer-te hybrid (Track M base), RNNT / CTC | 27.34 / 28.01 | 26.29 / 26.88 |
| IndicConformer 600M multilingual, RNNT (reference) | 26.1 | – |
| Whisper-small, Telugu | 201.3 | 204.0 |
| IndicConformer-hi hybrid, RNNT / CTC | 10.05 / 11.14 | 10.67 / 11.65 |
| Whisper-small, Hindi | 126.2 | 126.3 |

- **The 600M multilingual model on the full test set** (2,226 clips) scores 27.27 with RNNT and 28.34 with CTC. On
  OpenSLR-66 read speech it scores 20.94 ([RESULTS.md](RESULTS.md)).
- **Zero-shot Whisper-small cannot transcribe Telugu.** It writes Telugu script on only 30 of 478 clips.
- **It knows Hindi only weakly.** Its 126% on Hindi is mostly loops: 8% of clips repeat one word up to the token
  limit and carry 61% of the errors. Without them it scores 54%.
- **Greedy decoding inflates both zero-shot Whisper numbers.** It omits openai-whisper's temperature fallback. No
  fine-tuned arm loops, so no rule is affected.

### 4.2 Telugu: data, steps and learning rate

![Telugu dev-slice WER by data, steps and learning rate](figures/ladder_te.png)

**Dev-slice WER** (zero-shot: IndicConformer-te 26.29, Whisper-small 204.0):

| Rung | IC 1e-4, S | IC 1e-4, 4× S | IC 3e-5, S | IC 3e-5, 4× S | IC 1e-5, S | IC 1e-5, 4× S | Whisper, S | Whisper, 4× S |
|---|---|---|---|---|---|---|---|---|
| 4 h | 27.93 | 29.63 | 26.35 | 27.82 | **23.71** | 26.84 | 39.9 | – |
| 16 h | 25.18 | 26.59 | 24.80 | 25.56 | **23.51** | 25.17 | 30.6 | – |
| 64 h | 24.66 | 24.78 | – | – | 23.89 | 25.00 | 26.6 | 24.8 |
| full | **23.04** | 23.50 | – | – | 23.79 | 24.34 | 26.8 | **22.3** |

IC = IndicConformer-te. The 64 h and full arms at lr 1e-4, S also ran with seeds 14 and 15: 64 h scored 24.40
and 23.96, full 23.88 and 23.71.

**Test-slice WER, main ladder:**

| Arm | IndicConformer-te, lr 1e-4 | IndicConformer-te, lr 1e-5 | Whisper-small |
|---|---|---|---|
| Zero-shot | 27.3 (25.3–29.3) | 27.3 | 201.3 |
| 4 h | 28.9 | 24.7 | 46.6 |
| 16 h | 26.1 | 24.3 | 35.9 |
| 64 h | 25.1 | 24.4 | 30.1 |
| Full | **24.1** (22.2–26.0) | 24.2 | 29.5 |
| 64 h, 4× S | 25.2 | – | 27.6 |
| Full, 4× S | 24.6 | – | **24.7** (22.7–26.6) |

The lr 1e-5 test-slice numbers are descriptive: no test-slice rule was registered for that sweep.

**What the Telugu study shows:**

- **Fine-tuning on all of RESPIN buys about 3.2 points.** The best arm is the full pool at lr 1e-4 and 2,500
  steps: 24.1 on test and 23.0 on dev, against 27.3 and 26.3 at zero-shot. It also beats the 600M multilingual
  reference (26.1 on the test slice).
- **IndicConformer is data-limited.** Four times the steps never helped, at any rung or rate: M3, M10–M13, M18 and
  M19 all read DATA-LIMITED.
  - At lr 1e-4, on 64 h and the full pool, the extra steps change nothing measurable: +0.13 (M3) and +0.44.
  - Everywhere else they hurt, by 0.5–3.1 points: repeated passes overfit.
  - The full pool at 2,500 steps sees under half its clips once, and still edges out 10,000 steps on the point
    estimate. Unseen clips are what help.
- **Whisper-small is step-limited.** At 64 h, 4× the steps buys 2.49 points on test (V4). At 2,500 steps the full
  pool does not beat 64 h (V5, +0.16 on dev). At 10,000 steps it does, by 2.54 (V6). The flat step at 2,500
  steps meant the model never used the extra data, not that it was not needed.
- **The learning rate was a hidden variable.**
  - At lr 1e-4, the 4 h arm is worse than zero-shot (+1.65 on dev). At lr 1e-5 it is 2.58 points better (M15).
  - At lr 1e-5 the ladder is flat above 4 h: 16 h → 64 h is +0.38 (M20 fails), and 64 h → full is −0.09 (M21).
  - The right rate falls as data shrinks. lr 1e-5 beats 1e-4 at 64 h (M25), but not on the full pool (M26).
- **The prior got the early gain wrong and the late one right.** A scaling law fitted to published IndicWav2Vec
  numbers predicted 5.1–5.8 points of gain by 64 h; 2.2 were measured at lr 1e-4 (M4 fails). Its 64 h → full step
  fits the measurement (M5, M5b pass). The fitted curves are nearly flat (b ≈ 0.07) and describe no law here.
- **The best runs of the two tracks are level** (descriptive; no cross-track rule was registered).
  - IndicConformer: 24.1 test, 23.0 dev, after 19 minutes of training.
  - Whisper-small, full pool at 10,000 steps: 24.7 test, 22.3 dev, after 162 minutes.

  The lead flips between slices.
- **Dialects.** The test-slice dialect gap (worst dialect minus best) narrows from 6.8 at zero-shot to 3.8–4.3 at
  64 h and full. On dev it barely moves (8.3 → 7.8). M6 (fine-tuning does not widen the gap) is inconclusive.

**Telugu rule verdicts.**

| Track | Rules | Verdicts |
|---|---|---|
| M | 27 | 12 PASS, 3 FAIL (M4, M20, M26), 5 INCONCLUSIVE, 7 DATA-LIMITED |
| V | 6 | 4 PASS, 1 STEP-LIMITED, 1 INCONCLUSIVE |

### 4.3 Hindi replication

![Hindi dev-slice WER by data, steps and learning rate](figures/ladder_hi.png)

**Dev-slice WER** (zero-shot: IndicConformer-hi 10.67, Whisper-small 126.3):

| Rung | IC-hi 1e-4, S | IC-hi 1e-4, 4× S | IC-hi 1e-5, S | IC-hi 1e-5, 4× S | Whisper, S | Whisper, 4× S |
|---|---|---|---|---|---|---|
| 4 h | 14.48 | 14.98 | 10.74 | 14.14 | 23.26 | – |
| 16 h | 13.74 | 14.00 | 10.68 | 13.96 | 17.07 | – |
| 64 h | 13.43 | 13.05 | **10.65** | 13.70 | 14.92 | 11.77 |
| full | 13.53 | 13.01 | 10.79 | 13.56 | 14.67 | **10.53** |

- **Whisper-small replicates rule for rule** (HV1, HV2, HV4, HV6, HV7). More data helps up to 64 h; Whisper is
  step-limited at 64 h and on the full pool; the full pool beats 64 h once steps are not binding. Its best run
  (full pool, 10,000 steps: 10.76 test, 10.53 dev) matches the IndicConformer-hi zero-shot model, and it has not
  stopped improving (HV7).
- **RESPIN fine-tuning never beats the IndicConformer-hi checkpoint.**
  - At lr 1e-4, every fine-tuned arm is worse than zero-shot, by 2.3–4.3 points on dev.
  - At lr 1e-5 and 2,500 steps, every rung ties it (10.65–10.79 against 10.67; HM14, HM15).
  - At 10,000 steps every rung is about 3 points worse (HM19–HM22).
- **Strong updates end up in the same place.** Every Hindi run with a strong update (lr 1e-4, or 1e-5 for 10,000
  steps) lands at 13.0–15.0 on dev, whatever the data. That reads as if RESPIN Hindi training pulls this model
  towards about 13–14% on RESPIN's own dev set. A transcription convention that differs between RESPIN's train
  and dev/test splits would do this, and so would label noise in `train_small`. This is an interpretation, not a
  tested rule.
- **The architecture split recurs only partly.** IndicConformer is data-limited at 4 h, 16 h and 64 h, as on
  Telugu. On the full pool it turns step-limited (HM10, −0.51 on dev), and past 64 h more data stops helping
  (HM5, HM7).
- **Why the split exists stays open.** The Hindi arm was meant to tell "Whisper lacks Telugu" from "architecture".
  That test needs a Whisper that knows Hindi well, and Whisper-small knows it only weakly.

**Hindi rule verdicts.**

| Track | Rules | Verdicts |
|---|---|---|
| HM | 26 | 8 PASS, 2 FAIL, 8 INCONCLUSIVE, 7 DATA-LIMITED, 1 STEP-LIMITED |
| HV | 6 | 3 PASS, 2 STEP-LIMITED, 1 INCONCLUSIVE |

Of the 26 rules that carry a Telugu prediction, 17 replicate:

| Group | Replicate | Do not |
|---|---|---|
| Whisper | 5 of 5 | 0 |
| IndicConformer, lr 1e-4 | 8 | 3 |
| IndicConformer, lr 1e-5 | 4 | 6 |

### 4.4 Uncertainty: seeds and speakers

- **Seeds.** Three seeds of the Telugu 64 h arm span 0.70 points on dev, and three of the full arm span 0.84
  (23.04, 23.88, 23.71).
  - The bootstrap intervals do not include this. Contrasts of about half a point are within seed noise.
  - The full pool beats 64 h on all three seeds by the point estimate: −1.62, −0.53, −0.25. Only seeds 13 and 14
    pass (M5, M16); seed 15 is inconclusive (M17).
  - The full arm's three-seed mean (23.54) is level with the lr 1e-5 arms (23.51–23.89, one seed each).
- **Speakers.** Fine-tuning makes speakers differ more.
  - The intra-speaker correlation ρ is 0.04–0.09 for zero-shot models.
  - It is 0.15–0.20 for fine-tuned Whisper arms, and about 0.12 for fine-tuned IndicConformer arms.
  - So contrasts between fine-tuned arms are wider than the zero-shot pair's: half-widths of 0.8–1.6 points on the
    test slice. The dev slice, with 3× the clips, resolves 0.4–0.9.

### 4.5 Edge models (CTC only, int8)

| Release | Shipped arm | Why | Private Hugging Face repo |
|---|---|---|---|
| `indicconformer-te-ctc-r16_lr1e-5` | 16 h, lr 1e-5, 2,500 steps | lowest CTC dev WER of 25 Telugu arms (24.53) | `Yassharth/indicconformer-te-ctc-edge` |
| `indicconformer-hi-ctc-zs` | off-the-shelf | lowest CTC dev WER of 17 Hindi arms (11.65) | `Yassharth/indicconformer-hi-ctc-edge` |

#### Edge vs fine-tuned vs off-the-shelf

| Model | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| Off-the-shelf, RNNT decoder (as published) | 27.34 (25.3–29.3) | 26.29 (25.2–27.3) | 10.05 (9.1–11.0) | 10.67 (10.0–11.4) |
| Off-the-shelf, its own CTC head | 28.01 (26.0–30.0) | 26.88 (25.7–28.1) | 11.14 (10.2–12.1) | 11.65 (10.9–12.4) |
| Best fine-tuned, RNNT decoder | 24.12 (22.2–26.0) | 23.04 (21.9–24.2) | 10.73 (9.8–11.7) | 10.65 (10.0–11.3) |
| **Edge release** (int8, sherpa-onnx) | **25.91** (24.0–27.8) | **24.89** (23.8–26.0) | **11.39** (10.4–12.4) | **11.71** (11.0–12.4) |

"Best fine-tuned" is the fine-tuned arm with the lowest RNNT dev WER: the full pool at lr 1e-4 for Telugu (seed
13, the luckiest of three) and 64 h at lr 1e-5 for Hindi.

| Difference, points (negative = the first model is better) | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| **Edge − off-the-shelf** | **−1.43** (−2.61 … −0.24) | **−1.40** (−1.95 … −0.78) | **+1.34** (+0.79 … +1.92) | **+1.04** (+0.69 … +1.35) |
| **Edge − best fine-tuned** | **+1.79** (+0.54 … +3.02) | **+1.85** (+1.23 … +2.50) | +0.66 (−0.17 … +1.47) | **+1.06** (+0.55 … +1.57) |
| Best fine-tuned − off-the-shelf | −3.22 (−4.37 … −1.96) | −3.24 (−3.96 … −2.57) | +0.68 (+0.02 … +1.42) | −0.02 (−0.48 … +0.43) |
| Edge − off-the-shelf CTC head (same decoder type) | −2.10 (−3.15 … −0.99) | −1.99 (−2.54 … −1.41) | +0.26 (−0.10 … +0.61) | +0.06 (−0.19 … +0.30) |

- **Telugu: better than the off-the-shelf model, worse than the best fine-tuned one.**
  - It beats the published model on both slices: by 1.4 points against its RNNT decoder, and by 2.0–2.1 against
    its CTC head.
  - It keeps about 44% of the best fine-tuned model's 3.2-point gain, and trails it by 1.8.
- **Hindi: about one point behind the off-the-shelf model.**
  - It is 1.0–1.3 points behind the published RNNT decoder.
  - It is level with the same model's CTC head run in NeMo (+0.06 and +0.26, not measurable). Nothing was lost in
    export or quantisation.
- **Against the best fine-tuned model,** the edge model is 1.8 points behind on Telugu. On Hindi it is 1.1 behind
  on dev and not measurably different on test, where the fine-tuned model itself trails zero-shot.

#### Where the accuracy goes

From the published model to the release, one step at a time along the shipped arm (positive = the step costs
WER):

| Step | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| Fine-tuning (shipped arm, RNNT) | −3.06 (−4.02 … −2.15) | −2.78 (−3.42 … −2.15) | 0 (zero-shot ships) | 0 |
| RNNT decoder → CTC head | +1.17 (+0.33 … +2.00) | +1.03 (+0.50 … +1.57) | +1.08 (+0.56 … +1.60) | +0.98 (+0.70 … +1.24) |
| NeMo → ONNX export (fp32) | +0.00 (−0.15 … +0.13) | −0.06 (−0.11 … −0.01) | −0.03 (−0.11 … +0.06) | +0.02 (−0.05 … +0.10) |
| fp32 → int8 | +0.26 (−0.24 … +0.75) | +0.50 (+0.22 … +0.80) | +0.20 (−0.08 … +0.46) | −0.07 (−0.26 … +0.10) |
| onnxruntime → sherpa-onnx | +0.21 (−0.31 … +0.75) | −0.09 (−0.29 … +0.13) | +0.09 (−0.21 … +0.39) | +0.11 (−0.10 … +0.31) |

- **The decoder swap is the cost:** about 1 point in both languages.
- **The export is essentially exact,** within 0.06 points.
- **int8 costs 0.5 points at most,** measurable only on Telugu dev.
- **sherpa-onnx's own feature code changes nothing measurable.**

#### Fine-tuning can break the CTC head

![CTC head vs RNNT decoder, every arm](figures/ctc_vs_rnnt.png)

| Telugu arm | RNNT dev | CTC dev | CTC − RNNT |
|---|---|---|---|
| Off-the-shelf | 26.29 | 26.88 | +0.59 |
| **16 h, lr 1e-5 (shipped)** | 23.51 | **24.53** | +1.02 |
| Full, lr 1e-5 | 23.79 | 24.56 | +0.77 |
| 16 h, lr 3e-5 | 24.80 | 26.10 | +1.30 |
| 16 h, lr 1e-4 | 25.18 | 29.49 | +4.31 |
| **Full, lr 1e-4 (best RNNT)** | **23.04** | 29.08 | +6.04 |
| Full, lr 1e-4, 10,000 steps | 23.50 | 27.78 | +4.28 |
| Full, lr 1e-5, 10,000 steps | 24.34 | 28.35 | +4.01 |

- **The split is clean.** Every Telugu fine-tune at lr 1e-4, and every 10,000-step fine-tune at any rate, left the
  CTC head worse than the published model's (27.8–31.2). Every 2,500-step fine-tune at lr 3e-5 or 1e-5 improved
  it (24.5–26.7).
- **Choosing by the CTC head mattered.** Choosing the edge arm by its RNNT score would have shipped a CTC head
  4.6 points worse on dev than the release.
- **Why is untested.** The CTC loss carries weight 0.3 in the hybrid fine-tune. A strong update may move the
  shared encoder towards what the RNNT decoder needs faster than the lightly weighted CTC head can follow.
- **On Hindi** the CTC − RNNT gap stays about 1 point. Every fine-tuned CTC head is still worse than zero-shot's
  (12.4–16.0 against 11.65), as the RNNT decoders are.

#### Size and speed

| | Size | Real-time factor, Telugu dev | Real-time factor, Hindi dev |
|---|---|---|---|
| Hybrid checkpoint (`.nemo`: RNNT + CTC, 22-language head) | ~500 MB | – | – |
| `model.onnx` (fp32), onnxruntime | 482 MB | 0.021 | 0.027 |
| **`model.int8.onnx`, onnxruntime** | **186 MB** | **0.015** | **0.019** |
| `model.int8.onnx`, sherpa-onnx | 186 MB | 0.020 | 0.021 |

- **These are single runs** on one desktop CPU with 8 threads. A repeat of the Telugu runs, with identical
  transcripts, was 8–35% slower, so read them as ±30%.
- **Phones and Raspberry Pi are not measured.**
- **Long recordings.** Recordings over 30 s are transcribed in 30 s chunks; a word that straddles a chunk edge can
  be split.

#### Using the releases

- **Dashboard.** `streamlit run app/ablation_dashboard.py` has an **Edge models** tab. It shows this comparison
  and transcribes an uploaded WAV, FLAC, OGG or MP3 file on the CPU with either release.
- **Hugging Face.** Each release is in a private repository: the int8 and fp32 ONNX models, `tokens.txt`, the
  feature recipe, an upstream-NeMo `.nemo`, its evaluation files and a model card.
- **sherpa-onnx.** It loads `model.int8.onnx` with `OfflineRecognizer.from_nemo_ctc` ([EDGE.md](EDGE.md#running-it)).

### 4.6 Speech translation on the edge

*Added 2026-12-13.* The edge Telugu model now feeds a translation stage. IndicTrans2-Dist (200M), exported to ONNX
and quantised to int8, translates its output into English and Hindi on the device. The design, the pre-registered
rules and every number are in [TRANSLATION.md](TRANSLATION.md). All decisions were made and frozen on FLEURS dev;
FLEURS test was then decoded once, against human English and Hindi references.

| chrF++ on FLEURS test (95% CI) | Telugu → English | Telugu → Hindi |
|---|---|---|
| Reference transcript, punctuated → reference MT (the MT ceiling) | 64.1 (62.3–65.7) | 47.3 (45.4–49.2) |
| Full-size cascade: RNNT → reference MT | 56.8 (55.1–58.4) | 42.5 (40.8–44.2) |
| **Edge pipeline:** CTC int8 → IndicTrans2-Dist int8 | **55.6** (53.8–57.1) | **41.8** (40.1–43.4) |
| Whisper-small, translate (one model) | 20.4 (18.8–22.2) | – |

There are 472 test clips for English and 364 for Hindi, because FLEURS has fewer Hindi references.

- **The edge pipeline is within the pre-registered 2-point margin of the full-size cascade** (rule T7). It is
  −1.19 chrF++ (−1.86 … −0.59) behind into English and −0.71 (−1.19 … −0.20) into Hindi.
- **Missing punctuation costs more than the whole edge build.** The ASR writes no punctuation, which alone costs
  4.4 chrF++ into English and 2.5 into Hindi. ASR errors cost 2.9 and 2.3. The edge ASR and the int8 MT together
  cost 1.2 and 0.7.
- **On one desktop CPU** (4 threads), VAD, ASR and both translations run 13× faster than real time, with 1,480 MB
  peak memory. The Raspberry Pi runner and the Android app are built. Neither device has been measured yet, and
  rules T8 (real time) and T9 (memory) wait for those runs.
- **Across RESPIN's four dialects**, the edge pipeline's English output scores 60–72 chrF++ against a
  pseudo-reference (the reference MT on the human transcript); Telangana (D3) is lowest.

## 5. Discussion

- **For a deployed Telugu model, fine-tune short and gentle, and choose by the CTC head.**
  - A 2,500-step fine-tune at lr 1e-5 on 16 h of RESPIN, exported as CTC only and quantised to int8, beats the
    published full-size model by 1.4 points.
  - The fine-tune gains 3.1 points; the decoder swap and compression give back 1.6.
  - Choosing by RNNT score would have shipped a CTC head that is worse than the untouched model's.
- **Most of the remaining 1.8-point gap to the best fine-tuned model is the decoder swap.**
  - Switching the shipped arm from RNNT to CTC costs 1.0–1.2 points.
  - Compression costs 0.35–0.5.
  - The shipped arm's RNNT decoder is slightly behind the best arm's: 0.15 on test, 0.47 on dev.
  - The swap cost the untouched model only 0.6–0.7 points, so even gentle fine-tuning widened the gap between the
    two heads. A fine-tune that weights the CTC loss more, or a CTC-only fine-tune, is the obvious next lever.
- **The best full-size Telugu model is not settled.** The full pool at lr 1e-4 leads by a margin that seed noise
  covers, and Whisper-small at 10,000 steps is level with it. Opening the sealed test set should wait for a
  pre-registered head-to-head on the dev slice.
- **For IndicConformer, more Telugu audio helps less than the lr 1e-4 ladder suggested.** At a suitable rate, 4 h
  already buys most of the gain. Steps are never the lever.
- **The Hindi checkpoint is already strong on RESPIN,** and RESPIN Hindi training only pulls it down or leaves it
  level. Before more Hindi fine-tuning, the training transcripts should be checked against dev and test
  conventions.
- **Data-limited vs step-limited depends on the architecture,** and the Hindi replication confirms the pattern up
  to 64 h. The cause is not settled.

## 6. Limitations

1. **Seeds.** Only four arms ran with more than one seed. Seed-to-seed variance (0.7–0.8 points) is not in the
   intervals.
2. **Schedules.** There was one schedule per learning rate, and two step budgets (2,500 and 10,000).
3. **Slices.** Final numbers are on slices (478 Telugu / 601 Hindi test clips; 1,438 / 1,539 dev clips). The
   sealed test clips wait for a final configuration.
4. **Possible overlap.** IndicConformer's training data is undisclosed and RESPIN is public, so the zero-shot
   numbers may include overlap and be optimistic.
5. **Greedy Whisper.** Zero-shot Whisper is decoded greedily and loops on 8–10% of clips. No rule is affected.
6. **Memory spill.** The Telugu 64 h and full arms exceeded the card's 12 GB and spilled into system memory. That
   changed speed, not results. Both were rerun from scratch after a full disk killed their first attempts.
7. **Edge speed.** It was measured on one desktop CPU, ±30% between runs. No phone or Raspberry Pi was measured.
8. **Word boundaries.** WER is sensitive to the transcription's word-boundary convention: about 20% of Telugu word
   errors are boundary-only.
9. **Licence.** The RESPIN licence is unconfirmed. The AIKosh portal lists RESPIN-S1.0 as CC BY 4.0, but the
   dataset's own terms were unreachable. No audio, transcripts or fine-tuned weights are public; the edge models
   are in private repositories.

## 7. Reproducing

Settings are in `configs/ablation.yaml` (Telugu) and `configs/ablation_hi.yaml` (Hindi). Add
`--config configs/ablation_hi.yaml` for Hindi.

```powershell
telugu-asr ablation slice; telugu-asr ablation slice --which dev; telugu-asr ablation rungs
telugu-asr ablation run-v --arm all                 # Track V (Whisper-small), local GPU
telugu-asr ablation run-v --arm all --slice dev
telugu-asr ablation nemo-plan --nemo-path models/indicconformer_stt_te_hybrid_rnnt_large.nemo   # Track M jobs
wsl -d Ubuntu-22.04 -- bash tools/run_nemo_queue.sh zs r4 r16 ...                               # Track M in WSL
telugu-asr ablation analyze                         # runs/ablation*/summary.{json,md}: levels, contrasts, rules
python tools/edge_eval.py select --config configs/ablation.yaml       # which arm ships (CTC dev WER)
python tools/edge_eval.py compare --config configs/ablation.yaml --edge DIR --slice test --json DIR/eval/compare_test.json
python tools/report_figures.py                      # docs/figures/*.png
streamlit run app/ablation_dashboard.py             # dashboard, including the Edge models tab
```

The export and decoding steps of an edge release are in [EDGE.md](EDGE.md#building-a-release), and the Track M
setup in WSL is in [ABLATION.md](ABLATION.md#track-m-in-wsl).

## 8. Next steps

1. **Choose the full-size configuration, then open the seal.** Pre-register a head-to-head between IndicConformer
   (full pool, 2,500 steps) and Whisper-small (full pool, 10,000 steps) on the dev slice, averaging seeds. Then
   decode the chosen configuration once on the sealed test clips.
2. **A better edge model.** Try a fine-tune with a higher CTC loss weight, or a CTC-only fine-tune, chosen by the
   same dev-slice rule. It could close part of the 1.8-point Telugu gap.
3. **Measure the edge model on a device.** The translation bundle's benchmark covers the edge ASR too. Run it on a
   Raspberry Pi, and the Android app on a phone ([TRANSLATION.md](TRANSLATION.md#running-it)); rules T8 and T9
   wait for these runs.
4. **Hindi labels.** Compare per-error zero-shot against a fine-tuned arm, and check the transcription conventions
   of Hindi `train_small` against dev and test. That would tell label mismatch from overfitting.
5. **Licence.** Confirm the RESPIN terms, then make the edge repositories public.

## Related documents

| Document | Contents |
|---|---|
| [ABLATION_RESULTS.md](ABLATION_RESULTS.md) | Every rule, contrast, per-dialect table, scaling fit and caveat |
| [ABLATION.md](ABLATION.md) | Design, slices, prior, rule definitions, commands |
| [EDGE.md](EDGE.md) | Edge pipeline, release files, shipping and comparison rules |
| [TRANSLATION.md](TRANSLATION.md) | Edge speech translation (te→en, te→hi) built on the edge ASR: rules, FLEURS results, devices, Android app |
| [PUNCTUATION.md](PUNCTUATION.md) | The punctuation follow-up (trigger P1): Cadence-Fast against a full stop, rules U0–U8 |
| [RESULTS.md](RESULTS.md) | Zero-shot baseline of the 600M multilingual model: dialect, noise, gender, domain |
| [ARCHITECTURE.md](ARCHITECTURE.md) | The full speech-to-translation pipeline |
