# Fine-tuning ablation: results (Track V, Whisper-small)

Arms trained 2026-11-25 on one RTX 4070 (12 GB); estimators revised 2026-11-27. Design, rules and commands:
[ABLATION.md](ABLATION.md); every setting: `configs/ablation.yaml`. Regenerate everything below with
`telugu-asr ablation analyze` (→ `runs/ablation/summary.{json,md}`, not committed); browse it with
`streamlit run app/ablation_dashboard.py`.

## Status

| | |
|---|---|
| Track M (IndicConformer, the model we ship, rules M1–M6, M5b) | **Not started: P0.** Checkpoint access granted 2026-11-27 and the checkpoint is local; still needs AI4Bharat's NeMo fork on Linux. Track V does not retire this. |
| Track V rules V1–V3 | Pass |
| V4: is 64 h data-limited or step-limited? | **Step-limited.** 64 h at 10,000 steps beats 64 h at 2,500 by 2.49 (test) and 1.79 (dev). |
| V5: 64 h → full on the dev slice | **Inconclusive**, as allowed: +0.16 (−0.45 … +0.72). |
| V6: 64 h → full, both at 10,000 steps, dev slice | **Pass.** The full pool beats 64 h by 2.54 (−3.17 … −1.89) once steps are not binding. |

**What can be said now.** On Whisper-small, more data helps strongly up to 64 h (46.6 → 35.9 → 30.1 WER), and
the 4/16/64 h curve lands on the published RESPIN endpoint. Three things cannot be said:
- *That 64 h is enough data.* V6 refutes it. At 2,500 steps the binding constraint is training: four times
  the steps on the same 64 h buys 1.8–2.5 points, while 2.4× the data buys nothing measurable (V5). At 10,000
  steps the full pool beats 64 h by 2.54 on the dev slice (V6), and by 3.0 on the test slice. The flat
  64 h → full step at 2,500 steps meant the model never used the extra data, not that it was not needed.
  Data and steps interact: 4× steps buys 1.8 points on 64 h but 4.5 on the full pool (dev).
- *That the 4/16/64 h curve is a data-scaling law.* It is a fixed-compute curve. The 4 h rung sees its data
  about 17 times, the 64 h rung about 0.6 times, so the curve mixes data and passes.
- *That the prior predicted the full-run gain.* Re-derived at the real 155.89 h pool, the prior predicts 1.6–1.8
  points for 64 h → full, not the plan's 0.74 (which was for 98 h).

## Setup

| | |
|---|---|
| Model | `openai/whisper-small` (244M), language forced to Telugu |
| Test slice (frozen) | 478 RESPIN test clips, ≤ 3 per speaker, all 160 speakers, sha256 `e4995793f73d…` |
| Sealed | The other 1,748 test clips: no fine-tuned arm is decoded on them until a final config is chosen |
| Dev slice | All 1,438 RESPIN dev clips, 80 speakers, sha256 `e1ab68d02c9e…`; no speaker shared with train or test |
| Training pool | RESPIN `train_small`, check-audio clean: 155.89 h, 95,280 clips, 1,848 speakers |
| Rungs | Nested, dialect-balanced: 4 h (2,314 clips), 16 h (9,371), 64 h (38,527), full (95,280) |
| Compute | Every data arm exactly 2,500 optimizer steps at effective batch 16, lr 1e-5, 250 warm-up steps then linear decay, bf16; r64_long 10,000 steps |
| Selection | None: each arm's final weights are the arm; nothing is tuned on either slice |
| Statistics | 2,000-draw speaker bootstrap stratified by dialect, same draws for every arm (paired contrasts) |

Each 2,500-step arm took 41 minutes and peaked at 6.3 GB of GPU memory (PyTorch allocation).

## Rules

| Rule | Claim | Measured | 95% CI | Verdict |
|---|---|---|---|---|
| V1 | More data helps, 4 h → 16 h | −10.70 WER | −12.28 … −9.11 | **PASS** |
| V2 | More data helps, 16 h → 64 h | −5.79 WER | −7.12 … −4.47 | **PASS** |
| V3 | 4/16/64 h curve predicts the published endpoint (27.82 at 155.89 h, ± 2.0) | 27.92 predicted | 25.2 … 30.6 | **PASS** |
| V4 | Data- or step-limited at 64 h (64 h at 4× steps) | −2.49 WER | −3.99 … −0.98 | **STEP-LIMITED** |
| V5 | Full pool beats 64 h, dev slice | +0.16 WER | −0.45 … +0.72 | **INCONCLUSIVE** |
| V6 | Full pool beats 64 h once both train 10,000 steps, dev slice | −2.54 WER | −3.17 … −1.89 | **PASS** |
| *64 h → full, test slice (no rule)* | | *−0.60* | *−1.52 … +0.28* | *inconclusive* |

V4 and V5 (and M5b) were added on 2026-11-27, before r64_long finished and before anything was decoded on
the dev slice. No earlier threshold was changed.

## WER by arm (test slice)

| Arm | Hours | WER | 95% CI | D1 | D2 | D3 | D4 | Dialect gap (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 201.3 | 175.6–227.5 | 197.3 | 156.8 | 284.6 | 168.6 | 127.8 (63.6–221.4) |
| 4 h | 4.0 | 46.6 | 44.3–48.9 | 48.5 | 40.9 | 49.9 | 47.0 | 9.1 (4.6–15.6) |
| 16 h | 16.0 | 35.9 | 33.5–38.3 | 37.8 | 32.6 | 39.7 | 33.6 | 7.1 (3.3–14.4) |
| 64 h | 64.0 | 30.1 | 27.9–32.5 | 29.6 | 27.7 | 34.0 | 29.4 | 6.3 (2.6–13.4) |
| Full | 155.9 | 29.5 | 27.3–31.8 | 28.9 | 27.0 | 32.4 | 29.9 | 5.4 (2.0–11.8) |
| 64 h, 10,000 steps | 64.0 | 27.6 | 25.5–29.9 | | | | | 3.9 |
| Full, 10,000 steps | 155.9 | 24.7 | 22.7–26.6 | | | | | 3.9 |
| *IndicConformer 600M, zero-shot RNNT (reference)* | – | *26.1* | *24.2–27.9* | | | | | *10.7* |

Dialect gap = worst-dialect WER minus best-dialect WER. Zero-shot Whisper-small does not transcribe Telugu: it
loops, which is why its WER exceeds 100%.

## Paired contrasts (B − A, same clips, same bootstrap draws)

| A → B | Δ WER | 95% CI | P(B better) |
|---|---|---|---|
| zero-shot → 4 h | −154.67 | −181.43 … −128.78 | 1.00 |
| 4 h → 16 h | −10.70 | −12.28 … −9.11 | 1.00 |
| 16 h → 64 h | −5.79 | −7.12 … −4.47 | 1.00 |
| 64 h → full | −0.60 | −1.52 … +0.28 | 0.89 |
| 64 h → 64 h at 10,000 steps | −2.49 | −3.99 … −0.98 | 1.00 |
| full → full at 10,000 steps | −4.88 | −6.14 … −3.55 | 1.00 |

64 h at 10,000 steps → full at 10,000 steps is −3.0 on this slice. V6 reads the same contrast on the dev slice.

## Dev slice (1,438 clips, 80 speakers)

Nothing trains or selects on this slice. It was decoded once per arm after V4 and V5 were written.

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
test slice. Dev WERs are about 3–7 points lower than test: the dev speakers are easier, so levels are not
comparable across slices, only contrasts.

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

Zero-shot Whisper is left out: it loops on Telugu, and τ² is truncated in 90% of its draws.

**This reverses part of the earlier correction.** ρ ≈ 0.04 holds for the zero-shot 600M, but the fine-tuned arms
sit at ρ ≈ 0.15–0.20, the low end of the plan's 0.2–0.6. Speakers differ 1.5–2× as much after fine-tuning
(τ ≈ 9 points, against 4–6 for the zero-shot model). So the "clips are nearly independent" reading does not carry over to the arms being
compared. That is why the Track V contrasts (half-widths 0.9–1.6) are wider than the zero-shot pair's ±0.61.
On the same slice the intervals overlap (zero-shot 0.000–0.195 against fine-tuned 0.05–0.28). So the
difference is in the point estimates, and the fine-tuned interval excludes ρ ≈ 0.04 for every arm except 4 h.

## Scaling law and floor pinning

Fit of WER = a + c·h^−b on the 4/16/64 h arms gives a = 23.3, c = 43.1 and b = 0.44 (bootstrap 95% CI
0.23–0.68), with the floor a between 11.0 and 28.2. It predicts 27.9 (25.2–30.6) at 155.89 h, against the
published 27.82.

- **Floor pinning is not driving it.** The point fit's floor is free, and the floor is pinned at 0 in 0.1% of
  bootstrap draws.
- **The fit has three points for three parameters.** The curve passes through them exactly, so V3 is a weak test.
  The wide b and floor intervals are the honest uncertainty.
- **The full arm is a held-out check.** At 2,500 steps it measured 29.5 (27.3–31.8), 1.6 above the curve and
  inside both intervals. At 2,500 × 16 samples it sees under half the pool once.

## Prior re-derived at 155.89 h

The plan stated its full-run numbers at 98 h, but the full arm trains on 155.89 h. Evaluated at the real pool:

| Law | b | h-equivalent | Gain by 64 h | 64 h → full | Share of available gain at 64 h |
|---|---|---|---|---|---|
| Plan, as stated (98 h) | 0.32 | 14 h | 5.1 | 0.74 | 88% |
| Stated b = 0.32, at 155.89 h | 0.32 | 12.9 h | 5.41 | **1.56** | 78% |
| Refit b, at 155.89 h | 0.272 | 13.4 h | 5.82 | **1.82** | 76% |

The ladder fit's floor is not pinned under either law. M5 keeps the stated 0.74 as pre-registered; M5b tests
the re-derived value when Track M runs. This prior describes IndicConformer from its zero-shot point, so it is
not compared with the Whisper numbers.

## Slices and the seal

- **Per-speaker seeding.** Each speaker's draw now depends only on (seed, speaker), via sha256, so excluding or
  adding one speaker's clips cannot change another's. The dev slice uses it.
- **The test slice stays frozen on its original global-RNG draw.** Re-drawing it with per-speaker seeds would move
  374 of its 478 clips across the seal.
- **Hashes are pinned.** Every slice is pinned by a sha256 of its sorted ids in the config. `ablation slice`
  refuses to overwrite a pinned slice with a different draw. `run-v` refuses to decode on a slice whose hash
  does not match. Each arm records the hash it was decoded on, and analysis rejects an arm whose recorded hash
  differs.

## Caveats

1. **Whisper is the validation track, not the product.** Even the full-pool Whisper-small (29.5) is worse than the
   zero-shot IndicConformer 600M (26.1) on the same slice. The decisions (M1–M6) rest on Track M.
2. **The 4 h arm memorises.** 2,500 steps at batch 16 is about 17 passes over 4 h, and its training loss reached
   about 0. That is the cost of compute matching.
3. **One seed per arm.** Seed-to-seed variance is not in the intervals.
4. **The gap trend is descriptive.** The dialect gap narrows at every rung (9.1 → 5.4), but the intervals overlap.
5. **The RESPIN licence is unconfirmed.** No fine-tuned weights, audio or transcripts are published, only
   aggregate numbers.

## Next

1. **Track M (P0).** Checkpoint access is granted and the checkpoint is in `models/`. What remains is AI4Bharat's
   NeMo fork in WSL2 or on a rented Linux GPU, then `tools/nemo_finetune.py` on zs, then r4 end to end.
   The V4 result carries over as a warning: Track M's fixed 2,500 steps may also be step-limited, so its M3
   length arm matters as much as its data rungs.
2. **Settled on Whisper by V6.** The full pool helps once training is long enough. For Track M this means
   2,500 steps likely understates every rung, so the step budget should be decided before its rungs run.
   Whether the full pool at 10,000 steps is itself still step-limited is not tested.
3. **The sealed test clips stay sealed.** V5 was read on the dev slice.
