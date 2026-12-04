# Fine-tuning ablation: results

This is the running log of every rule and contrast. For a single summary of the whole study, with figures, see
the [full report](REPORT.md).

Two tracks ran on one RTX 4070 (12 GB):
- **Track V (Whisper-small):** trained 2026-11-25 to 2026-11-30.
- **Track M (Telugu IndicConformer):** trained 2026-12-01 and 2026-12-02.

Then two follow-ups and a release:
- **A learning-rate check on Track M**, plus two extra seeds (2026-12-02 and 12-03). See
  [Track M follow-up](#track-m-follow-up-learning-rate).
- **A Hindi replication of both tracks** (2026-12-02 and 12-03). See [Hindi replication](#hindi-replication).
- **CTC-only edge models** for Telugu and Hindi (2026-12-03). See [Edge models](#edge-models-ctc-only-int8).

Estimators were revised on 2026-11-27. Design, rules and commands are in [ABLATION.md](ABLATION.md). Every setting
is in `configs/ablation.yaml` (Telugu) and `configs/ablation_hi.yaml` (Hindi). Regenerate everything below with
`telugu-asr ablation analyze`, adding `--config configs/ablation_hi.yaml` for Hindi. It writes
`runs/ablation*/summary.{json,md}`, which are not committed. Browse the results with
`streamlit run app/ablation_dashboard.py`.

## Status

**Edge models (CTC only, int8): what they cost** ([details](#edge-models-ctc-only-int8))

WER (%) on RESPIN; differences in points with 95% intervals (negative = the edge model is better).

| | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| Off-the-shelf model (RNNT, as published) | 27.34 | 26.29 | 10.05 | 10.67 |
| Best fine-tuned model (RNNT) | 24.12 | 23.04 | 10.73 | 10.65 |
| **Edge release** (int8, sherpa-onnx) | **25.91** | **24.89** | **11.39** | **11.71** |
| **Edge − off-the-shelf** | **−1.43** (−2.61 … −0.24) | **−1.40** (−1.95 … −0.78) | **+1.34** (+0.79 … +1.92) | **+1.04** (+0.69 … +1.35) |
| **Edge − best fine-tuned** | **+1.79** (+0.54 … +3.02) | **+1.85** (+1.23 … +2.50) | **+0.66** (−0.17 … +1.47) | **+1.06** (+0.55 … +1.57) |

- **Telugu:** the 186 MB edge model **beats the off-the-shelf model** it came from by 1.4 points. It keeps about
  44% of the 3.2 points the best fine-tuned model gains, and trails that model by 1.8.
- **Hindi:** no fine-tune beat the off-the-shelf model, so the edge model is that model's own CTC head, about
  1 point behind its RNNT decoder.
- In both languages almost the whole cost is the decoder swap (RNNT → CTC, about 1 point). ONNX export, int8 and
  sherpa-onnx together add 0.5 or less.
- Both run about 50× faster than real time on a desktop CPU (8 threads).

**Track M (IndicConformer, the model we ship)**

| Rule | Verdict |
|---|---|
| M1, M2: more data helps at 2,500 steps | **Pass.** 4 h → 16 h −2.80, 16 h → 64 h −0.99. |
| M3: is 64 h data-limited or step-limited? | **Data-limited.** 64 h at 10,000 steps equals 64 h at 2,500: +0.13 (−0.69 … +0.94). |
| M4: the prior predicts the zero-shot → 64 h gain | **Fail.** Measured −2.23 (−3.47 … −0.98); the prior said −5.1 (stated) or −5.8 (refit). |
| M5, M5b: 64 h → full | **Pass.** −0.99 (−1.79 … −0.13). This fits the stated 0.74 and the re-derived 1.56. |
| M6: fine-tuning does not widen the dialect gap | **Inconclusive.** The gap narrows by 3.07 at 64 h, but the CI reaches +1.51, past the 1.0 margin. |
| M7–M9: more data helps at 10,000 steps | **Pass.** 4 h → 16 h −2.18; 16 h → 64 h −2.99; 64 h → full −1.29 (dev). |

**Track V (Whisper-small)**

| Rule | Verdict |
|---|---|
| V1–V3 | **Pass** |
| V4: is 64 h data-limited or step-limited? | **Step-limited.** 64 h at 10,000 steps beats 64 h at 2,500 by 2.49 (test) and 1.79 (dev). |
| V5: 64 h → full on the dev slice | **Inconclusive**, as allowed: +0.16 (−0.45 … +0.72). |
| V6: 64 h → full, both at 10,000 steps, dev slice | **Pass.** The full pool beats 64 h by 2.54 (−3.17 … −1.89) once steps are not binding. |

**Track M follow-up: learning rate** (dev slice; [details](#track-m-follow-up-learning-rate))

| Rules | Verdict |
|---|---|
| M12, M13, M18, M19: data- or step-limited at lr 1e-5, all four rungs | **Data-limited** everywhere: 4× the steps is worse by 0.5–3.1 points |
| M15 (M14): 4 h beats zero-shot at lr 1e-5 (3e-5) | **Pass**, −2.58 (inconclusive at 3e-5) |
| M20, M21: more data helps at lr 1e-5 | **Fail / inconclusive.** The ladder is flat at 1e-5. |
| M22, M23 (M24): more data helps at lr 1e-5 and 4× steps | **Pass** (24 inconclusive) |
| M25, M26: 1e-5 beats 1e-4 | **Pass at 64 h, fail on the full pool.** The best arm is still full, 1e-4. |
| M10, M11: data- or step-limited at lr 3e-5 | **Data-limited.** 4× the steps is worse by 1.47 (4 h) and 0.76 (16 h). |
| M16, M17: full pool beats 64 h, seeds 14 and 15 | **Pass / inconclusive** (−0.53, −0.25). Across three seeds the full arm spans 23.04–23.88 on dev. |

**Hindi replication** ([details](#hindi-replication))

| Rules | Verdict |
|---|---|
| Whisper: HV1, HV2, HV4, HV6, HV7 | **All five predictions replicate.** More data helps up to 64 h. Whisper is step-limited at 64 h and on the full pool. The full pool beats 64 h once steps are not binding. HV5 is inconclusive, as V5 was. |
| IndicConformer: HM1–HM3, HM8, HM9, HM11–HM13 | **Replicate.** More data helps up to 64 h. 4 h, 16 h and 64 h are data-limited. 4 h loses to zero-shot. |
| IndicConformer: HM5, HM7, HM10 | **Do not replicate.** Past 64 h, more data stops helping. On the full pool, 4× the steps helps (−0.51 on dev). |
| IndicConformer, every fine-tuned arm at lr 1e-4 | **Worse than zero-shot** (10.7 on dev) by 2.3–4.3 points. |
| IndicConformer at lr 1e-5: HM14–HM27 | **Fine-tuning never beats zero-shot.** At 2,500 steps every rung ties it (10.65–10.79 on dev); HM14 and HM15 are inconclusive where Telugu passed. At 4× the steps every rung is about 3 points worse (HM19–HM22). |
| Zero-shot Whisper-small | 126% WER, mostly loops. Without them it is 54%: it knows Hindi only weakly ([below](#zero-shot-whisper-small-on-hindi-the-126-is-mostly-loops)). |

## What can be said now

### Track M (IndicConformer-te)

- **The best arm is the full pool at 2,500 steps.**
  - It scores 24.1 WER on the test slice (22.2–26.0) and 23.0 on dev.
  - The zero-shot checkpoint scores 27.3 (test) and 26.3 (dev). Fine-tuning on all of RESPIN therefore buys
    about 3.2 points on both slices.
  - It also beats the 600M multilingual zero-shot reference (26.1 on the test slice).
  - *Seeds 14 and 15 (2026-12-03):* the same arm scores 23.88 and 23.71 on dev (25.05 and 24.69 on test). The
    reported run is the best of three. The three-seed mean, 23.54, is level with 16 h at lr 1e-5 (23.51, one seed).
- **Seed noise is as large as the half-point contrasts.** Across three seeds, 64 h spans 0.70 points on dev and
  the full pool 0.84. The bootstrap intervals cover clip and speaker sampling, not this. "Full beats 64 h" holds
  on all three seeds by the point estimate, but only seeds 13 and 14 pass (M5, M16; M17 is inconclusive).
- **More steps never help. Unlike Whisper, IndicConformer is data-limited.** This holds at all three learning
  rates: M10 and M11 (3e-5) and M12, M13, M18 and M19 (1e-5) read DATA-LIMITED at every rung.
  - At 64 h and on the full pool, four times the steps change nothing measurable: +0.13 at 64 h (M3), +0.44 on
    the full pool (test) and +0.46 (dev).
  - On the small rungs, extra steps make things worse: +1.51 at 4 h and +2.13 at 16 h on test (+1.70 and +1.41
    on dev). Repeated passes over a small set overfit.
  - Whisper behaves the opposite way (V4).
- **More data helps at every rung and at both step budgets** (M1, M2, M5, M7–M9).
  - At 2,500 steps, 64 h → full is −0.99 (test) and −1.62 (dev).
  - At 10,000 steps it is −0.67 (test, inconclusive) and −1.29 (dev, M7).
  - The full pool at 2,500 steps sees under half its clips once (0.42 passes), yet it beats the full pool at
    10,000 steps (1.7 passes) on the point estimate. Unseen clips are what help.
- ~~**A little data hurts.**~~ *Revised 2026-12-03: this was the learning rate.*
  - At lr 1e-4 and 2,500 steps, the 4 h arm is worse than zero-shot by 1.56 (+0.23 … +2.95) on test and 1.65
    on dev.
  - At lr 1e-5 the same 4 h arm beats zero-shot by 2.58 on dev (M15 passes). See
    [Track M follow-up](#track-m-follow-up-learning-rate).
- **The prior overestimates the early gain but gets the late one right.** It predicted 5.1–5.8 points for
  zero-shot → 64 h, and only 2.2 were measured (M4 fails). Its 64 h → full step is consistent with the
  measurement (M5, M5b).
- **The scaling fits describe no law here.**
  - Because 4 h is worse than zero-shot, both curves are nearly flat (b ≈ 0.07).
  - The 10,000-step fit pins its floor at 0 in 94% of bootstrap draws.
  - The held-out full-pool points land inside their intervals (24.1 measured vs 23.8 predicted; 24.6 vs 24.5).
    With intervals about 4 points wide, that shows little.
- **The best runs of the two tracks are level.** This comparison is descriptive: no paired rule was registered
  between tracks.
  - Best Whisper (full pool, 10,000 steps): 24.7 on test, 22.3 on dev.
  - Best IndicConformer (full pool, 2,500 steps): 24.1 on test, 23.0 on dev.
  - They are within a point of each other, and the lead flips between slices. IndicConformer gets there with
    19 minutes of training; Whisper needs 162.

### Track V (Whisper-small)

On Whisper-small, more data helps strongly up to 64 h (46.6 → 35.9 → 30.1 WER), and the 4/16/64 h curve lands
on the published RESPIN endpoint. Three things cannot be said:
- *That 64 h is enough data.* V6 refutes it.
  - At 2,500 steps the binding constraint is training. Four times the steps on the same 64 h buys 1.8–2.5
    points, while 2.4× the data buys nothing measurable (V5).
  - At 10,000 steps the full pool beats 64 h by 2.54 on the dev slice (V6) and by 3.0 on the test slice. The
    flat 64 h → full step at 2,500 steps meant the model never used the extra data, not that it was not needed.
  - Data and steps interact: 4× the steps buys 1.8 points on 64 h but 4.5 on the full pool (dev).
- *That the 4/16/64 h curve is a data-scaling law.* It is a fixed-compute curve. The 4 h rung sees its data
  about 17 times and the 64 h rung about once, so the curve mixes data and passes.
- *That the prior predicted the full-run gain.* Re-derived at the real 155.89 h pool, the prior predicts 1.6–1.8
  points for 64 h → full, not the plan's 0.74 (which was for 98 h). This prior describes IndicConformer; Track M
  tests it (M5, M5b).

## Common setup

| | |
|---|---|
| Test slice (frozen) | 478 RESPIN test clips, at most 3 per speaker, all 160 speakers, sha256 `e4995793f73d…` |
| Sealed | The other 1,748 test clips. No fine-tuned arm is decoded on them until a final config is chosen. |
| Dev slice | All 1,438 RESPIN dev clips, 80 speakers, sha256 `e1ab68d02c9e…`. No speaker is shared with train or test. |
| Training pool | RESPIN `train_small` after `check-audio`: 155.89 h, 95,280 clips, 1,848 speakers |
| Rungs | Nested and dialect-balanced: 4 h (2,314 clips), 16 h (9,371), 64 h (38,527), full (95,280) |
| Compute | Every data arm trains exactly 2,500 optimizer steps at effective batch 16. `_long` arms train 10,000. |
| Selection | None. Each arm's final weights are the arm, and nothing is tuned on either slice. |
| Statistics | 2,000-draw speaker bootstrap, stratified by dialect, with the same draws for every arm (paired contrasts) |

At 2,500 steps × 16 clips, the 4 h rung sees its clips about 17 times and 64 h about once. The full pool sees
0.42 of its clips. At 10,000 steps these become about 69, 4 and 1.7 passes.

## Track M: IndicConformer-te

### Setup

| | |
|---|---|
| Model | `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large`, the Telugu-only hybrid RNNT-CTC model. Decoded with the RNNT head, language id `te`. |
| Software | AI4Bharat's NeMo fork (`nemo-v2`, NeMo 1.23) in WSL2 Ubuntu 22.04. Setup: `tools/nemo_wsl_setup.sh`. |
| Optimisation | lr 1e-4; cosine schedule with 250 warm-up steps, decaying to 1e-6; micro-batch 8 × 2 accumulation; gradient clip 1.0 |
| Precision | bf16, with the RNNT loss in fp32 (numba, which compiles NeMo's RNNT kernels, has no bf16) |

The 4 h and 16 h arms trained at 0.35 s per step, 14–15 minutes per 2,500 steps, and peaked at 8.6–9.6 GB.
The 64 h and full arms peaked at 13.3–13.5 GB, which is more than the card's 12 GB. The Windows driver then
spills into shared system memory, and those arms ran at 0.46–1.47 s per step. The spill is the likely cause of
the slowdown; it was not measured directly. It changes speed, not results.

### Rules

| Rule | Claim | Measured | 95% CI | Verdict |
|---|---|---|---|---|
| M1 | More data helps, 4 h → 16 h | −2.80 | −3.78 … −1.86 | **PASS** |
| M2 | More data helps, 16 h → 64 h | −0.99 | −1.84 … −0.18 | **PASS** |
| M3 | Data- or step-limited at 64 h (64 h at 4× steps) | +0.13 | −0.69 … +0.94 | **DATA-LIMITED** |
| M4 | Prior predicts the zero-shot → 64 h gain (−5.1 stated, −5.8 refit) | −2.23 | −3.47 … −0.98 | **FAIL** |
| M5 | Prior predicts 64 h → full buys little (−0.74) | −0.99 | −1.79 … −0.13 | **PASS** |
| M5b | Prior at the real 155.89 h pool predicts 64 h → full (−1.56 stated, −1.82 refit) | −0.99 | −1.79 … −0.13 | **PASS** |
| M6 | Fine-tuning does not widen the dialect gap (zero-shot → 64 h, margin 1.0) | −3.07 | −6.20 … +1.51 | **INCONCLUSIVE** |
| M7 | Full pool beats 64 h, both at 10,000 steps, dev slice | −1.29 | −1.74 … −0.83 | **PASS** |
| M8 | More data helps at 10,000 steps, 4 h → 16 h | −2.18 | −3.38 … −0.99 | **PASS** |
| M9 | More data helps at 10,000 steps, 16 h → 64 h | −2.99 | −4.07 … −1.96 | **PASS** |

- M1–M6 were written in the original plan.
- M5b was added on 2026-11-27.
- M7–M9 and the 10,000-step ladder were added on 2026-12-01. At that point only the zero-shot arm had been
  decoded, and a 50-step smoke test had been scored informally.
- No threshold was changed.

M5b passes on the stated slope (1.56 lies inside the interval); the refit slope's 1.82 lies just outside it.

### WER by arm (test slice)

| Arm | Hours | Steps | WER | 95% CI | D1 | D2 | D3 | D4 | Dialect gap (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 0 | 27.3 | 25.3–29.3 | 23.2 | 30.0 | 29.5 | 27.0 | 6.8 (3.7–12.4) |
| 4 h | 4.0 | 2,500 | 28.9 | 26.8–30.9 | 24.2 | 31.1 | 30.8 | 29.9 | 6.9 (3.7–12.6) |
| 16 h | 16.0 | 2,500 | 26.1 | 24.2–27.9 | 23.4 | 26.3 | 28.8 | 26.1 | 5.4 (2.2–10.7) |
| 64 h | 64.0 | 2,500 | 25.1 | 23.2–27.0 | 22.6 | 26.0 | 25.6 | 26.4 | 3.8 (1.6–9.5) |
| **Full** | 155.9 | 2,500 | **24.1** | 22.2–26.0 | 21.5 | 24.6 | 25.8 | 24.7 | 4.3 (2.0–9.9) |
| 4 h | 4.0 | 10,000 | 30.4 | 28.2–32.5 | 26.8 | 32.1 | 31.8 | 31.2 | 5.2 (2.5–11.7) |
| 16 h | 16.0 | 10,000 | 28.2 | 26.3–30.2 | 24.3 | 29.2 | 30.6 | 29.2 | 6.3 (2.6–12.1) |
| 64 h | 64.0 | 10,000 | 25.2 | 23.3–27.2 | 22.6 | 25.2 | 25.7 | 27.5 | 4.9 (2.1–10.4) |
| Full | 155.9 | 10,000 | 24.6 | 22.7–26.5 | 22.0 | 24.5 | 24.9 | 27.0 | 5.0 (2.2–9.9) |
| *IndicConformer 600M, zero-shot (reference)* | – | – | *26.1* | *24.2–27.9* | *19.9* | *30.6* | *27.6* | *26.8* | *10.7 (6.6–16.4)* |

### Paired contrasts (B − A, same clips, same bootstrap draws)

| A → B | Δ test | 95% CI | Δ dev | 95% CI |
|---|---|---|---|---|
| zero-shot → 4 h | +1.56 | +0.23 … +2.95 | +1.65 | +0.92 … +2.42 |
| 4 h → 16 h (M1) | −2.80 | −3.78 … −1.86 | −2.75 | −3.38 … −2.14 |
| 16 h → 64 h (M2) | −0.99 | −1.84 … −0.18 | −0.52 | −0.92 … −0.10 |
| 64 h → full (M5) | −0.99 | −1.79 … −0.13 | −1.62 | −2.05 … −1.20 |
| 4 h → 4 h at 10,000 steps | +1.51 | +0.34 … +2.67 | +1.70 | +1.07 … +2.37 |
| 16 h → 16 h at 10,000 steps | +2.13 | +1.11 … +3.15 | +1.41 | +0.88 … +1.91 |
| 64 h → 64 h at 10,000 steps (M3) | +0.13 | −0.69 … +0.94 | +0.12 | −0.37 … +0.63 |
| full → full at 10,000 steps | +0.44 | −0.53 … +1.36 | +0.46 | −0.10 … +0.97 |
| 4 h → 16 h, at 10,000 steps (M8) | −2.18 | −3.38 … −0.99 | −3.05 | −3.86 … −2.28 |
| 16 h → 64 h, at 10,000 steps (M9) | −2.99 | −4.07 … −1.96 | −1.80 | −2.29 … −1.25 |
| 64 h → full, at 10,000 steps (M7 on dev) | −0.67 | −1.50 … +0.11 | −1.29 | −1.74 … −0.83 |

Every ordering agrees in sign between the two slices.

### Dev slice

| Arm | 2,500 steps: WER (95% CI) | Gap | 10,000 steps: WER (95% CI) | Gap |
|---|---|---|---|---|
| Zero-shot | 26.3 (25.2–27.3) | 8.3 | | |
| 4 h | 27.9 (26.8–29.1) | 6.8 | 29.6 (28.5–30.8) | 9.4 |
| 16 h | 25.2 (24.1–26.3) | 7.2 | 26.6 (25.5–27.7) | 8.5 |
| 64 h | 24.7 (23.5–25.9) | 8.1 | 24.8 (23.8–25.9) | 8.4 |
| Full | **23.0** (21.9–24.2) | 7.8 | 23.5 (22.4–24.7) | 9.7 |

On the test slice the dialect gap narrows from 6.8 at zero-shot to 3.8–4.3 at 64 h and full. On dev it barely
moves (8.3 → 7.8–8.1). M6 is inconclusive on the test slice, and the dev slice gives no reason to think
fine-tuning narrows the gap.

### Scaling fits

Each fit is WER = a + c·(h + h₀)^−b. It anchors zero-shot at the prior's h-equivalent, h₀ = 13.4 h, and fits
the three rungs at one step count, holding out the full pool.

| Steps | b (95% CI) | Floor a | Floor pinned at 0 | Full pool: measured | Full pool: predicted |
|---|---|---|---|---|---|
| 2,500 | 0.07 (0.05–0.83) | 0.1 | 28% of draws | 24.1 | 23.8 (21.9–26.1) |
| 10,000 | 0.07 (0.05–0.09) | 0.0 | 94% of draws; also in the point fit | 24.6 | 24.5 (22.3–26.7) |

Four points for three parameters, and the 4 h point sits above zero-shot. A power law cannot bend that way, so
the fit flattens to b ≈ 0.07 with the floor near 0. The held-out points land, but with ~4-point intervals the
check is weak. The prior's b = 0.32 is not recovered.

### Caveats (Track M)

1. **One seed per arm, except 64 h and full at lr 1e-4 (three seeds).** Seed-to-seed variance is not in the
   intervals. The extra seeds measure it: 0.70 points (64 h) and 0.84 (full) across three seeds on dev. Contrasts
   of about 0.5 points (16 h → 64 h on dev, full → full at 10,000 steps) are within it.
2. **One step budget and one learning rate per arm.** "More steps hurt the small rungs" holds at lr 1e-4 with a
   cosine schedule. *Since tested:* a lower learning rate does rescue 4 h, and extra steps still hurt at 1e-5.
   See [Track M follow-up](#track-m-follow-up-learning-rate).
3. **The 64 h and full arms each ran twice.** Their first attempts failed on 2026-12-01 when the C: drive
   filled:
   - 64 h finished training but failed to save its model.
   - Full died at start-up.

   Neither attempt produced a transcript. Both were rerun from scratch with the same seed, and every number
   here comes from the reruns.
4. **The loss is fp32 while the model is bf16.** This is NeMo's own upcast path, forced on because numba has
   no bf16.

## Track M follow-up: learning rate

The grid's lr 1e-4 could explain two of its findings: 4 h worse than zero-shot, and extra steps hurting small
rungs. The check came in two dated rule blocks, each written before its arms trained:
- **M10–M17 (2026-12-02):** a sweep at 4 h and 16 h, at lr 3e-5 and 1e-5, each at S and 4× S. Also seeds 14 and 15
  of 64 h and full.
- **M18–M26 (same day, after the sweep's S arms):** the 64 h and full rungs at 1e-5.

Every rule reads on the dev slice. M10, M11 (3e-5 at 4× S) and M16, M17 (seeds) trained on 2026-12-03.

**Dev WER** (zero-shot 26.29):

| Rung | 1e-4, S | 1e-4, 4× S | 3e-5, S | 3e-5, 4× S | 1e-5, S | 1e-5, 4× S |
|---|---|---|---|---|---|---|
| 4 h | 27.93 | 29.63 | 26.35 | 27.82 | **23.71** | 26.84 |
| 16 h | 25.18 | 26.59 | 24.80 | 25.56 | **23.51** | 25.17 |
| 64 h | 24.66 (seeds 14, 15: 24.40, 23.96) | 24.78 | – | – | 23.89 | 25.00 |
| full | **23.04** (seeds 14, 15: 23.88, 23.71) | 23.50 | – | – | 23.79 | 24.34 |

| Rule | Claim (dev slice) | Δ | 95% CI | Verdict |
|---|---|---|---|---|
| M10 | Data- or step-limited at 4 h, lr 3e-5 | +1.47 | +0.93 … +2.05 | **DATA-LIMITED** |
| M11 | Data- or step-limited at 16 h, lr 3e-5 | +0.76 | +0.19 … +1.37 | **DATA-LIMITED** |
| M12 | Data- or step-limited at 4 h, lr 1e-5 | +3.13 | +2.57 … +3.70 | **DATA-LIMITED** |
| M13 | Data- or step-limited at 16 h, lr 1e-5 | +1.66 | +1.15 … +2.16 | **DATA-LIMITED** |
| M18 | Data- or step-limited at 64 h, lr 1e-5 | +1.11 | +0.67 … +1.53 | **DATA-LIMITED** |
| M19 | Data- or step-limited on the full pool, lr 1e-5 | +0.54 | +0.02 … +1.02 | **DATA-LIMITED** |
| M14 | 4 h beats zero-shot at lr 3e-5 | +0.07 | −0.58 … +0.70 | **INCONCLUSIVE** |
| M15 | 4 h beats zero-shot at lr 1e-5 | −2.58 | −3.23 … −1.95 | **PASS** |
| M20 | More data helps at lr 1e-5, 16 h → 64 h | +0.38 | +0.10 … +0.66 | **FAIL** |
| M21 | Full pool beats 64 h at lr 1e-5 | −0.09 | −0.32 … +0.11 | **INCONCLUSIVE** |
| M22 | Full pool beats 64 h at lr 1e-5, both at 4× S | −0.66 | −0.96 … −0.38 | **PASS** |
| M23 | More data helps at lr 1e-5 and 4× S, 4 h → 16 h | −1.66 | −2.13 … −1.21 | **PASS** |
| M24 | More data helps at lr 1e-5 and 4× S, 16 h → 64 h | −0.17 | −0.51 … +0.17 | **INCONCLUSIVE** |
| M25 | lr 1e-5 beats 1e-4 at 64 h | −0.78 | −1.32 … −0.25 | **PASS** |
| M26 | lr 1e-5 beats 1e-4 on the full pool | +0.75 | +0.19 … +1.36 | **FAIL** |
| M16 | Full pool beats 64 h, seed 14 | −0.53 | −0.98 … −0.10 | **PASS** |
| M17 | Full pool beats 64 h, seed 15 | −0.25 | −0.67 … +0.19 | **INCONCLUSIVE** |

What changes:
- **"A little data hurts" was the learning rate.** At 1e-5, 4 h of RESPIN buys 2.58 points over zero-shot
  (M15), most of the 3.25 that the best arm buys.
- **At 1e-5 the data ladder is flat at 2,500 steps.** The contrasts are 4 h → 16 h −0.20 (−0.50 … +0.11), then
  16 h → 64 h +0.38 (M20 fails), then 64 h → full −0.09 (M21). Most of the 1e-4 ladder's slope was the small
  rungs recovering from a rate too high for them.
- **"More steps never help IndicConformer" survives.** 4× the steps is worse at every rung at 1e-5 (M12, M13, M18,
  M19) and at 3e-5 (M10, M11), as at 1e-4. Because the extra passes hurt small rungs most, more data helps again
  at 4× S (M22, M23).
- **The best arm is unchanged, but its lead is partly seed luck.** Full pool, 1e-4, 2,500 steps scores 23.04 on
  dev. 1e-4 beats 1e-5 on the full pool (M26 fails), while 1e-5 wins at 64 h and below (M25), so the right rate
  falls as data shrinks. But M26 compares single seeds. The full arm's other two seeds score 23.88 and 23.71, and
  their mean with seed 13 (23.54) is within seed noise of every 1e-5 arm (23.51–23.89).
- **Seeds (M16, M17).** The full pool beats 64 h on all three seeds by the point estimate (−1.62, −0.53, −0.25 on
  dev); seeds 13 and 14 pass. The direction of M5 holds; its size does not.
- At 1e-5 on the test slice, 4 h / 16 h / 64 h / full score 24.71 / 24.27 / 24.40 / 24.20, against 24.12 for
  the 1e-4 full arm. This is descriptive; no test-slice rule was registered for the sweep.

## Track V: Whisper-small

### Setup

| | |
|---|---|
| Model | `openai/whisper-small` (244M), language forced to Telugu |
| Optimisation | lr 1e-5, 250 warm-up steps then linear decay, bf16 |

Each 2,500-step arm took 41 minutes and peaked at 6.3 GB of GPU memory (PyTorch allocation). The 10,000-step
arms took 162–163 minutes.

### Rules

| Rule | Claim | Measured | 95% CI | Verdict |
|---|---|---|---|---|
| V1 | More data helps, 4 h → 16 h | −10.70 WER | −12.28 … −9.11 | **PASS** |
| V2 | More data helps, 16 h → 64 h | −5.79 WER | −7.12 … −4.47 | **PASS** |
| V3 | 4/16/64 h curve predicts the published endpoint (27.82 at 155.89 h, ± 2.0) | 27.92 predicted | 25.2 … 30.6 | **PASS** |
| V4 | Data- or step-limited at 64 h (64 h at 4× steps) | −2.49 WER | −3.99 … −0.98 | **STEP-LIMITED** |
| V5 | Full pool beats 64 h, dev slice | +0.16 WER | −0.45 … +0.72 | **INCONCLUSIVE** |
| V6 | Full pool beats 64 h once both train 10,000 steps, dev slice | −2.54 WER | −3.17 … −1.89 | **PASS** |
| *64 h → full, test slice (no rule)* | | *−0.60* | *−1.52 … +0.28* | *inconclusive* |

V4, V5 and M5b were added on 2026-11-27, before r64_long finished and before anything was decoded on the dev
slice. No earlier threshold was changed.

### WER by arm (test slice)

| Arm | Hours | WER | 95% CI | D1 | D2 | D3 | D4 | Dialect gap (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 201.3 | 175.6–227.5 | 197.3 | 156.8 | 284.6 | 168.6 | 127.8 (63.6–221.4) |
| 4 h | 4.0 | 46.6 | 44.3–48.9 | 48.5 | 40.9 | 49.9 | 47.0 | 9.1 (4.6–15.6) |
| 16 h | 16.0 | 35.9 | 33.5–38.3 | 37.8 | 32.6 | 39.7 | 33.6 | 7.1 (3.3–14.4) |
| 64 h | 64.0 | 30.1 | 27.9–32.5 | 29.6 | 27.7 | 34.0 | 29.4 | 6.3 (2.6–13.4) |
| Full | 155.9 | 29.5 | 27.3–31.8 | 28.9 | 27.0 | 32.4 | 29.9 | 5.4 (2.0–11.8) |
| 64 h, 10,000 steps | 64.0 | 27.6 | 25.5–29.9 | | | | | 3.9 |
| Full, 10,000 steps | 155.9 | 24.7 | 22.7–26.6 | | | | | 3.9 |

The dialect gap is worst-dialect WER minus best-dialect WER.

Zero-shot Whisper-small does not transcribe Telugu (analysed 2026-12-03):
- It writes Telugu script on only 30 of 478 clips. The rest come out in Devanagari (244), Kannada (156) or
  Latin (29).
- 46 clips (10%) loop, repeating one word to the token limit, and carry 52% of all errors.
- Without them the WER is still 107.5, mostly deletions and substitutions.
- No fine-tuned arm loops. Compare zero-shot Whisper on Hindi in the
  [Hindi replication](#zero-shot-whisper-small-on-hindi-the-126-is-mostly-loops).

### Paired contrasts (B − A, same clips, same bootstrap draws)

| A → B | Δ WER | 95% CI | P(B better) |
|---|---|---|---|
| zero-shot → 4 h | −154.67 | −181.43 … −128.78 | 1.00 |
| 4 h → 16 h | −10.70 | −12.28 … −9.11 | 1.00 |
| 16 h → 64 h | −5.79 | −7.12 … −4.47 | 1.00 |
| 64 h → full | −0.60 | −1.52 … +0.28 | 0.89 |
| 64 h → 64 h at 10,000 steps | −2.49 | −3.99 … −0.98 | 1.00 |
| full → full at 10,000 steps | −4.88 | −6.14 … −3.55 | 1.00 |

On this slice, 64 h at 10,000 steps → full at 10,000 steps is −3.0. V6 reads the same contrast on the dev slice.

### Dev slice

Nothing trains or selects on this slice. Each arm was decoded on it once, after V4 and V5 were written.

| Arm | WER | 95% CI | Dialect gap |
|---|---|---|---|
| Zero-shot | 204.0 | 184.1–224.4 | 53.8 |
| 4 h | 39.9 | 38.1–41.8 | 8.8 |
| 16 h | 30.6 | 29.1–32.1 | 6.0 |
| 64 h | 26.6 | 25.3–27.9 | 6.4 |
| Full | 26.8 | 25.5–28.1 | 5.4 |
| 64 h, 10,000 steps | 24.8 | 23.7–25.9 | 5.4 |
| Full, 10,000 steps | 22.3 | 21.3–23.3 | 7.2 |

| A → B | Δ WER | 95% CI |
|---|---|---|
| 4 h → 16 h | −9.35 | −10.22 … −8.49 |
| 16 h → 64 h | −3.98 | −4.66 … −3.29 |
| 64 h → full (V5) | +0.16 | −0.45 … +0.72 |
| 64 h → 64 h at 10,000 steps | −1.79 | −2.72 … −0.86 |
| 64 h at 10,000 → full at 10,000 steps (V6) | −2.54 | −3.17 … −1.89 |
| full → full at 10,000 steps | −4.50 | −5.30 … −3.70 |

The dev slice reproduces every test-slice ordering, with contrast half-widths of 0.6–0.9 against 1.3–1.6 on the
test slice. Dev WERs are about 3–7 points lower than test because the dev speakers are easier. So levels cannot
be compared across slices, only contrasts.

### Scaling law and floor pinning

Fitting WER = a + c·h^−b on the 4/16/64 h arms gives a = 23.3, c = 43.1 and b = 0.44 (bootstrap 95% CI
0.23–0.68), with the floor a between 11.0 and 28.2. It predicts 27.9 (25.2–30.6) at 155.89 h, against the
published 27.82.

- **Floor pinning is not driving it.** The point fit's floor is free, and the floor is pinned at 0 in 0.1% of
  bootstrap draws.
- **The fit has three points for three parameters.** The curve passes through them exactly, so V3 is a weak test.
  The wide b and floor intervals are the honest uncertainty.
- **The full arm is a held-out check.** At 2,500 steps it measured 29.5 (27.3–31.8), 1.6 above the curve and
  inside both intervals.

## Hindi replication

All of this was pre-registered on 2026-12-02 in `configs/ablation_hi.yaml`, before any Hindi arm ran. Each rule
names the Telugu result it replicates and the verdict that result predicts, and the analysis reports whether the
prediction held. Everything matches the Telugu study: ladder, compute budget (S = 2,500 steps at effective batch
16), statistics, runners and hyperparameters. IndicConformer keeps lr 1e-4, as the Telugu rules M25/M26 decided.

### Setup

| | |
|---|---|
| Models | `ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large` (Hindi-only; RNNT head; language id `hi`) and `openai/whisper-small` (language forced to Hindi) |
| Training pool | RESPIN Hindi `train_small` after `check-audio`: 128.47 h, 85,800 clips, five dialects (D1–D5) |
| Rungs | Nested and dialect-balanced: 4 h (2,514 clips), 16 h (10,190), 64 h (41,730), full (85,800) |
| Test slice (frozen) | 601 clips, at most 3 per speaker, all 201 test speakers, sha256 `44b16f45fb51…`. The other 1,687 test clips are sealed. |
| Dev slice | All 1,539 dev clips, 100 speakers, sha256 `3987b9be1642…` |

Hindi clips average 5.4 s, against 5.9 s for Telugu.
- **IndicConformer** peaked at 7.0–11.2 GB and never spilled out of GPU memory. It trained 2,500 steps in
  13.5 minutes, against 19–35 minutes for the Telugu 64 h and full arms.
- **Whisper** took 39 minutes per 2,500 steps and 154–155 minutes per 10,000.

### IndicConformer-hi (lr 1e-4)

| Arm | Test WER (95% CI) | Dev WER (95% CI) |
|---|---|---|
| **Zero-shot** | **10.05** (9.1–11.0) | **10.67** (10.0–11.4) |
| 4 h | 14.69 (13.5–15.7) | 14.48 (13.8–15.1) |
| 16 h | 13.97 (12.8–15.0) | 13.74 (13.1–14.4) |
| 64 h | 13.41 (12.4–14.4) | 13.43 (12.8–14.1) |
| Full | 13.62 (12.5–14.6) | 13.53 (12.9–14.2) |
| 4 h, 10,000 steps | 15.22 (14.0–16.3) | 14.98 (14.3–15.7) |
| 16 h, 10,000 steps | 14.42 (13.2–15.5) | 14.00 (13.3–14.7) |
| 64 h, 10,000 steps | 13.09 (12.0–14.2) | 13.05 (12.4–13.7) |
| Full, 10,000 steps | 13.28 (12.2–14.3) | 13.01 (12.4–13.6) |

| Rule | Slice | Claim | Δ | 95% CI | Verdict | Telugu predicted |
|---|---|---|---|---|---|---|
| HM1 | test | More data helps, 4 h → 16 h | −0.72 | −1.17 … −0.29 | **PASS** | PASS: replicates |
| HM2 | test | More data helps, 16 h → 64 h | −0.56 | −0.98 … −0.15 | **PASS** | PASS: replicates |
| HM3 | test | Data- or step-limited at 64 h | −0.32 | −0.75 … +0.15 | **DATA-LIMITED** | DATA-LIMITED: replicates |
| HM5 | dev | Full pool beats 64 h | +0.10 | −0.11 … +0.31 | **INCONCLUSIVE** | PASS: does not replicate |
| HM6 | test | Fine-tuning does not widen the dialect gap | −1.25 | −3.47 … +2.37 | **INCONCLUSIVE** | (none) |
| HM7 | dev | Full pool beats 64 h, both at 10,000 steps | −0.04 | −0.28 … +0.21 | **INCONCLUSIVE** | PASS: does not replicate |
| HM8 | test | More data helps at 10,000 steps, 4 h → 16 h | −0.80 | −1.26 … −0.31 | **PASS** | PASS: replicates |
| HM9 | test | More data helps at 10,000 steps, 16 h → 64 h | −1.32 | −1.80 … −0.85 | **PASS** | PASS: replicates |
| HM10 | dev | Data- or step-limited on the full pool | −0.51 | −0.74 … −0.29 | **STEP-LIMITED** | DATA-LIMITED: does not replicate |
| HM11 | dev | Data- or step-limited at 4 h | +0.50 | +0.19 … +0.82 | **DATA-LIMITED** | DATA-LIMITED: replicates |
| HM12 | dev | Data- or step-limited at 16 h | +0.27 | −0.03 … +0.54 | **DATA-LIMITED** | DATA-LIMITED: replicates |
| HM13 | dev | 4 h beats zero-shot | +3.81 | +3.24 … +4.39 | **FAIL** | FAIL: replicates |

- **Every fine-tuned arm is worse than zero-shot**: by 2.3–4.3 points on dev and 3.0–5.2 on test.
  - The Hindi checkpoint starts far stronger than the Telugu one (10.7 against 26.3 on dev), and fine-tuning on
    RESPIN at lr 1e-4 degrades it.
  - Telugu showed 1e-4 is too high for small rungs. So HM14–HM27 re-ran the ladder at 1e-5. They were added at
    21:25 on 2026-12-02, after these results and before any of those arms trained. See
    [below](#indicconformer-hi-at-lr-1e-5): it does not help.
- **Replicates.** Within fine-tuning, more data helps up to 64 h at both budgets (HM1, HM2, HM8, HM9). 64 h is
  data-limited (HM3). Extra steps do not help the small rungs (HM11, HM12). 4 h loses to zero-shot (HM13).
- **Does not replicate.**
  - Past 64 h the data ladder is flat: the full pool does not beat 64 h, at either budget (HM5, HM7; both
    within ±0.1).
  - On the full pool, 4× the steps helps (HM10 STEP-LIMITED, −0.51 on dev), where Telugu was flat.

### IndicConformer-hi at lr 1e-5

Rules HM14–HM27, written before any of these arms trained (2026-12-02, 21:25). Trained 2026-12-03.

| Arm (lr 1e-5) | Test WER (95% CI) | Dev WER (95% CI) |
|---|---|---|
| **Zero-shot** | **10.05** (9.1–11.0) | **10.67** (10.0–11.4) |
| 4 h | 10.99 (10.0–11.9) | 10.74 (10.1–11.4) |
| 16 h | 10.82 (9.9–11.7) | 10.68 (10.0–11.3) |
| 64 h | 10.73 (9.8–11.7) | 10.65 (10.0–11.3) |
| Full | 10.82 (9.9–11.8) | 10.79 (10.2–11.4) |
| 4 h, 10,000 steps | 14.49 (13.4–15.6) | 14.14 (13.5–14.8) |
| 16 h, 10,000 steps | 14.27 (13.2–15.3) | 13.96 (13.3–14.6) |
| 64 h, 10,000 steps | 13.88 (12.8–14.9) | 13.70 (13.0–14.4) |
| Full, 10,000 steps | 13.55 (12.5–14.6) | 13.56 (12.9–14.2) |

| Rule | Claim (dev slice) | Δ | 95% CI | Verdict | Telugu predicted |
|---|---|---|---|---|---|
| HM14 | 4 h beats zero-shot | +0.07 | −0.40 … +0.52 | **INCONCLUSIVE** | PASS: does not replicate |
| HM15 | Full pool beats zero-shot | +0.12 | −0.35 … +0.58 | **INCONCLUSIVE** | PASS: does not replicate |
| HM16 | More data helps, 4 h → 16 h | −0.06 | −0.23 … +0.12 | **INCONCLUSIVE** | INCONCLUSIVE: replicates |
| HM17 | More data helps, 16 h → 64 h | −0.03 | −0.18 … +0.10 | **INCONCLUSIVE** | FAIL: does not replicate |
| HM18 | Full pool beats 64 h | +0.14 | +0.02 … +0.27 | **FAIL** | INCONCLUSIVE: does not replicate |
| HM19 | Data- or step-limited at 4 h | +3.40 | +3.05 … +3.76 | **DATA-LIMITED** | DATA-LIMITED: replicates |
| HM20 | Data- or step-limited at 16 h | +3.27 | +2.95 … +3.61 | **DATA-LIMITED** | DATA-LIMITED: replicates |
| HM21 | Data- or step-limited at 64 h | +3.06 | +2.69 … +3.42 | **DATA-LIMITED** | (none) |
| HM22 | Data- or step-limited on the full pool | +2.77 | +2.43 … +3.12 | **DATA-LIMITED** | (none) |
| HM23 | More data helps at 4× S, 4 h → 16 h | −0.18 | −0.41 … +0.05 | **INCONCLUSIVE** | PASS: does not replicate |
| HM24 | More data helps at 4× S, 16 h → 64 h | −0.25 | −0.43 … −0.09 | **PASS** | (none) |
| HM25 | Full pool beats 64 h, both at 4× S | −0.14 | −0.27 … −0.01 | **PASS** | (none) |
| HM26 | lr 1e-5 beats 1e-4 at 64 h | −2.78 | −3.18 … −2.39 | **PASS** | PASS: replicates |
| HM27 | lr 1e-5 beats 1e-4 on the full pool | −2.73 | −3.13 … −2.31 | **PASS** | FAIL: does not replicate |

"(none)": the Telugu rule it replicates was still training when HM14–HM27 were written, so no verdict was
predicted.

- **Fine-tuning on RESPIN never beats this zero-shot model.** At 2,500 steps every rung ties zero-shot on dev
  (10.65–10.79 against 10.67; HM14, HM15) and is slightly worse on test (10.73–10.99 against 10.05). On Telugu
  the same 1e-5 runs bought 2.4–2.8 points (M15).
- **The gentler rate only removes the damage.** 1e-5 beats 1e-4 by 2.7–2.8 points at 64 h and on the full pool
  (HM26, HM27), because 1e-4 made things worse, not because 1e-5 makes them better.
- **More steps hurt at every rung, by about 3 points** (HM19–HM22). Telugu at 1e-5 lost 0.5–3.1.
- **Runs that go far end up in the same place.** Every Hindi run with a strong update (lr 1e-4, or 1e-5 for
  10,000 steps) lands at 13.0–15.0 on dev, whatever the data. The short 1e-5 runs stay near zero-shot. That
  reads as if RESPIN Hindi training pulls this model towards about 13–14% on RESPIN's own dev set. Why is
  untested: a transcription convention that differs between RESPIN's train and dev/test splits would do it, and
  so would label noise in `train_small`. This is an interpretation, not a rule.
- **The data ladder is flat at 1e-5** (HM16–HM18 within ±0.14), as on Telugu at 1e-5 (M20, M21).

### Whisper-small (Hindi)

| Arm | Test WER (95% CI) | Dev WER (95% CI) |
|---|---|---|
| Zero-shot | 126.22 (104.7–148.0) | 126.28 (114.0–138.9) |
| 4 h | 24.77 (22.2–28.4) | 23.26 (22.0–24.5) |
| 16 h | 17.14 (16.0–18.3) | 17.07 (16.1–18.1) |
| 64 h | 15.22 (14.1–16.4) | 14.92 (13.9–15.9) |
| Full | 15.07 (14.0–16.2) | 14.67 (13.8–15.6) |
| 64 h, 10,000 steps | 12.27 (11.3–13.3) | 11.77 (11.0–12.6) |
| **Full, 10,000 steps** | **10.76** (9.8–11.7) | **10.53** (9.8–11.3) |

| Rule | Slice | Claim | Δ | 95% CI | Verdict | Telugu predicted |
|---|---|---|---|---|---|---|
| HV1 | test | More data helps, 4 h → 16 h | −7.63 | −10.84 … −5.58 | **PASS** | PASS: replicates |
| HV2 | test | More data helps, 16 h → 64 h | −1.93 | −2.67 … −1.21 | **PASS** | PASS: replicates |
| HV4 | test | Data- or step-limited at 64 h | −2.95 | −3.68 … −2.21 | **STEP-LIMITED** | STEP-LIMITED: replicates |
| HV5 | dev | Full pool beats 64 h | −0.25 | −0.62 … +0.11 | **INCONCLUSIVE** | (none; V5 was inconclusive) |
| HV6 | dev | Full pool beats 64 h, both at 10,000 steps | −1.25 | −1.70 … −0.81 | **PASS** | PASS: replicates |
| HV7 | dev | Data- or step-limited on the full pool | −4.15 | −4.63 … −3.65 | **STEP-LIMITED** | STEP-LIMITED: replicates |

- **Every Whisper prediction replicates, and the shape matches Telugu.** At 2,500 steps the 64 h → full step is
  flat (HV5, −0.25). At 10,000 steps the full pool beats 64 h (HV6, −1.25). 4× the steps buys 3.15 points at
  64 h and 4.15 on the full pool (dev). As on Telugu, the flat step at 2,500 steps means the model never used
  the extra data, not that it was not needed.
- **The best Whisper arm matches the IndicConformer-hi zero-shot model.** Full pool at 10,000 steps scores 10.76
  on test and 10.53 on dev, against 10.05 and 10.67. It beats every fine-tuned IndicConformer-hi arm at lr 1e-4
  (13.0–15.2). It has also not stopped improving with steps (HV7). It took 155 minutes of training, against 13.5
  minutes for an IndicConformer arm. This comparison is descriptive: no cross-track rule was registered.

### Zero-shot Whisper-small on Hindi: the 126% is mostly loops

The Hindi config's stated reading, written before the runs, assumed that *"Whisper-small transcribes Hindi
zero-shot but loops on Telugu"*. A breakdown of its test-slice output (2026-12-03) shows both halves are only
partly right.

| Zero-shot Whisper-small, test slice | Hindi | Telugu |
|---|---|---|
| WER (substitutions / deletions / insertions) | 126.2 (49.3 / 5.0 / 71.9) | 201.3 (59.0 / 41.0 / 101.3) |
| Hypotheses in the right script | 600 of 601 (Devanagari) | 30 of 478 (also Devanagari 244, Kannada 156, Latin 29) |
| Median hypothesis / reference length | 1.00 | 0.80 |
| Clips that loop (one word repeated to the token limit) | 49 (8%), carrying 61% of all errors | 46 (10%), carrying 52% |
| WER without the looping clips | **54.3** (substitutions 45.1) | **107.5** |

- **It does transcribe Hindi, but weakly.** Outside the loops its errors are mostly near-miss spellings.
  Reference *ऋण गारंटी को अमीर और भरोसेमंद आदमी ही दे सकता है*, hypothesis *रिन गरन्टी को आमीर और
  भरोसे मन्द आदनी ही दे सकता है*. That is far from IndicConformer's 10%.
- **It loops on Hindi about as often as on Telugu.** Every loop has the same form (*अगर तो तो तो …*). Our Whisper
  decoding is greedy: one beam, up to 440 new tokens. It omits openai-whisper's temperature fallback and
  compression-ratio check, which exist to catch exactly this. So both languages' zero-shot Whisper numbers are
  inflated.
- **No contrast a rule reads is affected.** No fine-tuned Whisper arm loops, except 1 of 601 clips at Hindi 4 h.
  IndicConformer never loops. The loops touch only zero-shot → 4 h, and no rule reads that contrast for Whisper.
- **What this does to the replication's logic.** The Hindi arm was meant to separate two explanations of the
  Telugu split (Whisper step-limited, IndicConformer data-limited): Whisper's missing Telugu, or architecture.
  That test needs a Whisper that knows Hindi, and Whisper-small knows it only weakly. Whisper is step-limited on
  Hindi too (HV4, HV7), and that fits both explanations: it may still be learning the language. The replication
  shows whether the split recurs in a second language, but not why.

### What the replication says

- **The Telugu split recurs in Hindi, partly.**
  - Whisper repeats the Telugu pattern rule for rule: step-limited at 64 h and on the full pool.
  - IndicConformer is data-limited at 4 h, 16 h and 64 h, as on Telugu.
  - On the full pool it turns step-limited (HM10), and data past 64 h stops helping (HM5, HM7).
  - So the split holds at 64 h and below and blurs on the full pool.
- **Why the split exists stays open.**
  - The stated reading said a Whisper that turned data-limited on Hindi would point to its missing Telugu. It
    did not turn data-limited, which argues against "missing Telugu" as the whole story.
  - The zero-shot breakdown limits that argument: Whisper-small's Hindi is weak too.
- **A strong zero-shot model changes the question.** On Hindi, fine-tuning at lr 1e-4 makes IndicConformer worse,
  and at lr 1e-5 it only ties (HM14–HM27). RESPIN fine-tuning does not beat this model at any rate, data size or
  step budget tried. The Hindi edge model is therefore the off-the-shelf checkpoint's CTC head.

## Edge models (CTC only, int8)

For edge devices we ship the IndicConformer encoder with one language's CTC head, exported to ONNX and quantised
to int8 ([EDGE.md](EDGE.md)): one forward pass and a frame-wise argmax, no autoregressive decoder. Two things were
fixed in EDGE.md on 2026-12-03 before any CTC result was read:
- **Which model ships:** the Track M arm, off-the-shelf included, with the lowest CTC WER on the dev slice.
- **What is compared:** the rows and differences below.

The comparisons are descriptive, not pre-registered rules. Each language's table is one paired speaker bootstrap,
with the analysis's 2,000 draws.

| Release | Shipped arm | Private Hugging Face repo |
|---|---|---|
| `indicconformer-te-ctc-r16_lr1e-5` | 16 h, lr 1e-5, 2,500 steps | `Yassharth/indicconformer-te-ctc-edge` |
| `indicconformer-hi-ctc-zs` | off-the-shelf (zero-shot) | `Yassharth/indicconformer-hi-ctc-edge` |

### Edge vs fine-tuned vs off-the-shelf

| Model | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| Off-the-shelf, RNNT decoder (as published) | 27.34 (25.3–29.3) | 26.29 (25.2–27.3) | 10.05 (9.1–11.0) | 10.67 (10.0–11.4) |
| Off-the-shelf, its own CTC head | 28.01 (26.0–30.0) | 26.88 (25.7–28.1) | 11.14 (10.2–12.1) | 11.65 (10.9–12.4) |
| Best fine-tuned, RNNT decoder | 24.12 (22.2–26.0) | 23.04 (21.9–24.2) | 10.73 (9.8–11.7) | 10.65 (10.0–11.3) |
| **Edge release** (int8, sherpa-onnx) | **25.91** (24.0–27.8) | **24.89** (23.8–26.0) | **11.39** (10.4–12.4) | **11.71** (11.0–12.4) |

"Best fine-tuned" is the fine-tuned arm with the lowest RNNT dev WER: full pool at lr 1e-4 for Telugu (seed 13,
the luckiest of three; see the seeds above), 64 h at lr 1e-5 for Hindi.

| Difference (points; negative = the first model is better) | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| **Edge − off-the-shelf** | **−1.43** (−2.61 … −0.24) | **−1.40** (−1.95 … −0.78) | **+1.34** (+0.79 … +1.92) | **+1.04** (+0.69 … +1.35) |
| **Edge − best fine-tuned** | **+1.79** (+0.54 … +3.02) | **+1.85** (+1.23 … +2.50) | +0.66 (−0.17 … +1.47) | **+1.06** (+0.55 … +1.57) |
| Best fine-tuned − off-the-shelf | −3.22 (−4.37 … −1.96) | −3.24 (−3.96 … −2.57) | +0.68 (+0.02 … +1.42) | −0.02 (−0.48 … +0.43) |
| Edge − off-the-shelf CTC head (same decoder type) | −2.10 (−3.15 … −0.99) | −1.99 (−2.54 … −1.41) | +0.26 (−0.10 … +0.61) | +0.06 (−0.19 … +0.30) |

- **Telugu: the edge model is better than the off-the-shelf model, and worse than the best fine-tuned one.** It
  beats the published model on both slices: by 1.4 points against its RNNT decoder, and by 2.0–2.1 against its
  CTC head. It keeps about 44% of the best fine-tuned model's 3.2-point gain, and trails it by 1.8.
- **Hindi: the edge model costs about one point.** Fine-tuning never beat zero-shot (HM14–HM27), so the release
  is the off-the-shelf model's CTC head. It is 1.0–1.3 points behind the published RNNT decoder, and level with
  that model's CTC head run in NeMo (+0.06 to +0.26, not measurable).
- **Against the best fine-tuned model,** the edge model is 1.8 points behind on Telugu. On Hindi it is 1.1
  behind on dev and not measurably different on test, where the fine-tuned model itself trails zero-shot.

### Where the accuracy goes

From the published model to the release, one step at a time along the shipped arm (positive = the step costs WER):

| Step | Telugu test | Telugu dev | Hindi test | Hindi dev |
|---|---|---|---|---|
| Fine-tuning (shipped arm, RNNT) | −3.06 (−4.02 … −2.15) | −2.78 (−3.42 … −2.15) | 0 (zero-shot ships) | 0 |
| RNNT decoder → CTC head | +1.17 (+0.33 … +2.00) | +1.03 (+0.50 … +1.57) | +1.08 (+0.56 … +1.60) | +0.98 (+0.70 … +1.24) |
| NeMo → ONNX export (fp32) | +0.00 (−0.15 … +0.13) | −0.06 (−0.11 … −0.01) | −0.03 (−0.11 … +0.06) | +0.02 (−0.05 … +0.10) |
| fp32 → int8 | +0.26 (−0.24 … +0.75) | +0.50 (+0.22 … +0.80) | +0.20 (−0.08 … +0.46) | −0.07 (−0.26 … +0.10) |
| onnxruntime → sherpa-onnx | +0.21 (−0.31 … +0.75) | −0.09 (−0.29 … +0.13) | +0.09 (−0.21 … +0.39) | +0.11 (−0.10 … +0.31) |

- **The decoder swap is the cost:** about 1 point in both languages.
- **The export is essentially exact,** within 0.06 points. The CTC-only model reproduces the hybrid's CTC
  log-probs exactly (difference 0.0). The small remainder between the NeMo and ONNX runs fits float differences
  between numpy and torch features and between runtimes; it was not traced further.
- **int8 costs 0.5 points at most,** measurable only on Telugu dev. sherpa-onnx's own feature code changes nothing
  measurable.

### Fine-tuning can break the CTC head

The shipping rule ranks arms by their CTC head, and that turned out to matter. On Telugu (CTC dev WER of every
arm in `runs/ablation/edge/selection.json`):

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
  CTC head worse than the published model's (27.8–31.2), even where the RNNT decoder improved. Every 2,500-step
  fine-tune at lr 3e-5 or 1e-5 improved it (24.5–26.7).
- **So the best RNNT model would have made a poor edge model.** The full-pool 1e-4 arm's CTC head scores 29.08 on
  dev, 4.6 points behind the shipped arm's (24.53) and 2.2 behind the untouched model's.
- **Why is untested.** The CTC loss carries weight 0.3 in the hybrid fine-tune. A stronger update may move the
  shared encoder towards what the RNNT decoder needs, faster than the lightly weighted CTC head can follow.
- **On Hindi the gap stays about 1 point,** but every fine-tuned CTC head is still worse than zero-shot's
  (12.4–16.0 against 11.65), as the RNNT decoders are.

### Size and speed

| | Size | Real-time factor, Telugu dev | Real-time factor, Hindi dev |
|---|---|---|---|
| Hybrid checkpoint (`.nemo`, RNNT + CTC, 22-language head) | ~500 MB | – | – |
| `model.onnx` (fp32), onnxruntime | 482 MB | 0.021 | 0.027 |
| `model.int8.onnx`, onnxruntime | 186 MB | 0.015 | 0.019 |
| `model.int8.onnx`, sherpa-onnx | 186 MB | 0.020 | 0.021 |

These are single runs on one desktop CPU with 8 threads. A repeat of the Telugu runs, with identical transcripts,
was 8–35% slower (0.028 / 0.020 / 0.022), so read them as ±30%. Phones and Raspberry Pi are not measured.

Both releases can be tried in the dashboard's **Edge models** tab: upload a WAV, FLAC, OGG or MP3 file and it
transcribes it on the CPU.

## Speaker variance: τ with shrinkage

The earlier ρ ≈ 0.03 came from a one-way ANOVA on per-clip WER rates. It had no interval, was unweighted by
clip length, and was measured on one model, the zero-shot 600M. The revised estimator works on word counts:

- **Within-speaker noise** is one dispersion per word, pooled over all speakers. This is full shrinkage of the
  per-speaker variance, which 3 clips cannot estimate.
- **τ², the between-speaker variance of WER**, comes from a positive-part DerSimonian–Laird estimator.
- **The bootstrap** reports intervals, the share of draws where τ² is truncated at 0, and the mean
  empirical-Bayes shrinkage of speaker WERs.
- **The design effect** is also measured directly: speaker-bootstrap variance over clip-bootstrap variance.

| System, slice | τ (WER pts) | ρ | τ² truncated | Mean shrinkage | Design effect |
|---|---|---|---|---|---|
| 600M zero-shot RNNT, full test | 4.15 (2.93–5.08) | 0.042 (0.021–0.063) | 0% | 0.63 | 1.21 |
| 600M zero-shot RNNT, test slice | 5.87 (0.00–9.22) | 0.085 (0.000–0.195) | 6% | 0.78 | 1.07 |
| Whisper 4 h, test slice | 8.86 (4.80–11.70) | 0.153 (0.048–0.253) | 0% | 0.65 | 1.33 |
| Whisper 16 h, test slice | 9.87 (6.77–12.08) | 0.196 (0.099–0.279) | 0% | 0.58 | 1.45 |
| Whisper 64 h, test slice | 9.35 (6.47–11.44) | 0.189 (0.095–0.280) | 0% | 0.59 | 1.43 |
| Whisper full, test slice | 8.81 (6.14–10.71) | 0.177 (0.089–0.252) | 0% | 0.61 | 1.44 |
| IndicConformer-te zero-shot, test slice | 4.33 (0.00–7.66) | 0.045 (0.000–0.137) | 20% | | |
| IndicConformer-te 64 h, test slice | 6.51 (3.00–8.79) | 0.120 (0.026–0.222) | 0% | | |
| IndicConformer-te full, test slice | 6.50 (2.45–8.86) | 0.119 (0.018–0.213) | 1% | | |

Zero-shot Whisper is left out: it loops on Telugu, and τ² is truncated in 90% of its draws.

**This reverses part of the earlier correction.**
- ρ ≈ 0.04 holds for zero-shot models.
- Fine-tuned arms sit higher: ρ ≈ 0.15–0.20 for Whisper, the low end of the plan's 0.2–0.6, and about 0.09–0.14
  for IndicConformer.
- Speakers differ more after fine-tuning, so the "clips are nearly independent" reading does not carry over to
  the arms being compared. That is why the contrasts here (half-widths 0.8–1.6 on the test slice) are wider than
  the zero-shot pair's ±0.61.
- On the same slice the intervals overlap, so the difference is in the point estimates.

## Prior re-derived at 155.89 h

The plan stated its full-run numbers at 98 h, but the full arm trains on 155.89 h. Evaluated at the real pool:

| Law | b | h-equivalent | Gain by 64 h | 64 h → full | Share of available gain at 64 h |
|---|---|---|---|---|---|
| Plan, as stated (98 h) | 0.32 | 14 h | 5.1 | 0.74 | 88% |
| Stated b = 0.32, at 155.89 h | 0.32 | 12.9 h | 5.41 | **1.56** | 78% |
| Refit b, at 155.89 h | 0.272 | 13.4 h | 5.82 | **1.82** | 76% |

Track M measured 2.23 for the gain by 64 h (M4 fails) and 0.99 for 64 h → full (M5 and M5b pass). The prior
gets the size of the late step about right. It overstates how much of the gain arrives early, because a few
hours of fine-tuning cost IndicConformer accuracy instead of adding it.

## Slices and the seal

- **Per-speaker seeding.** Each speaker's draw depends only on (seed, speaker), via sha256. Excluding or adding
  one speaker's clips cannot change another's. The dev slice uses this scheme.
- **The test slice stays frozen on its original global-RNG draw.** Re-drawing it with per-speaker seeds would
  move 374 of its 478 clips across the seal.
- **Hashes are pinned.** Every slice is pinned in the config by a sha256 of its sorted ids:
  - `ablation slice` refuses to overwrite a pinned slice with a different draw.
  - `run-v` refuses to decode on a slice whose hash does not match.
  - Each arm of both tracks records the hash it was decoded on, and analysis rejects an arm whose recorded hash
    differs.
- **The sealed 1,748 test clips are still untouched by every fine-tuned arm of both tracks.**

## Caveats (both tracks)

1. **One seed per arm**, except Telugu IndicConformer 64 h and full at lr 1e-4 (three seeds each). Seed-to-seed
   variance is not in the intervals; on those two arms it spans 0.7–0.8 points on dev.
2. **Small rungs memorise.** 2,500 steps at batch 16 is about 17 passes over 4 h, and 10,000 steps about 69.
   That is the cost of compute matching. Whisper's training loss on the 4 h rung reached about 0, and
   IndicConformer's 4 h arms end worse than zero-shot.
3. **The gap trend is descriptive.** On Whisper the dialect gap narrows at every rung (9.1 → 5.4), but the
   intervals overlap. On IndicConformer it narrows on test and not on dev.
4. **The RESPIN licence is unconfirmed.** No fine-tuned weights, audio or transcripts are published, only
   aggregate numbers. The edge models sit in private Hugging Face repositories until the terms are confirmed.
   - The Government of India's AIKosh portal lists RESPIN-S1.0 as CC BY 4.0.
   - The dataset's own terms PDF was unreachable on 2026-12-03.
5. **Zero-shot Whisper is decoded greedily.** It runs without openai-whisper's temperature fallback, so it loops
   on 8–10% of clips in both languages. Fine-tuned arms do not loop, so contrasts between trained arms are
   unaffected.

## Next

1. **Choose the config to ship, and only then open the seal.** Two candidates are level:
   - IndicConformer-te on the full pool at 2,500 steps: 24.1 test, 23.0 dev, 19 minutes of training.
   - Whisper-small on the full pool at 10,000 steps: 24.7 test, 22.3 dev, 162 minutes.

   Any head-to-head between them should be pre-registered as a dated rule, then read on the dev slice. The
   chosen config is decoded once on the sealed 1,748 clips. Given the seeds, a single-seed lead of half a point
   is not enough to choose on. The CTC-only edge builds are [below](#edge-models-ctc-only-int8) and in
   [EDGE.md](EDGE.md).
2. **For IndicConformer, steps are not the lever, and the learning rate must fall as data shrinks.** Extra steps
   never helped at either rate.
   - At lr 1e-5, 4 h already buys 2.6 of the 3.25 points the best arm buys.
   - Above 4 h the data ladder is flat at 1e-5, and 1e-4 is better only on the full pool.
   - More Telugu audio helps less than the 1e-4 ladder suggested.
3. **Seed variance is now measured, and it is large.** Three seeds of 64 h and full span 0.7–0.8 points on dev.
   Any future rule that reads a half-point contrast should average seeds, or widen its interval by the seed
   spread.
4. **Memory.** The 64 h and full arms exceed 12 GB and spill. Splitting the micro-batch is not a free fix: the
   encoder uses BatchNorm, so 4 × 4 is not equivalent to 8 × 2. Every Track M arm keeps 8 × 2.
5. **Why RESPIN fine-tuning hurts IndicConformer-hi.** No rate, data size or step budget beat zero-shot
   (HM14–HM27), and every strong update lands at 13–14% dev WER. A per-error comparison of zero-shot against a
   fine-tuned arm, plus a check of transcription conventions in Hindi `train_small` against dev and test, would
   tell label mismatch from overfitting.
6. **A better edge model.** The fine-tunes that kept the CTC head healthy were short and gentle. A fine-tune with
   a higher CTC loss weight, or a CTC-only fine-tune, could close part of the 1.8-point Telugu gap between the
   edge release and the best fine-tuned model. It would be chosen by the same dev-slice rule.
