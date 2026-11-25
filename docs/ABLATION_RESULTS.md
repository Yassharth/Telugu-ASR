# Fine-tuning ablation: results (Track V, Whisper-small)

Run 2026-11-25 on one RTX 4070 (12 GB). Design, rules and commands: [ABLATION.md](ABLATION.md); every setting:
`configs/ablation.yaml`. Regenerate the numbers below with `telugu-asr ablation analyze`
(→ `runs/ablation/summary.{json,md}`, not committed); browse them with `streamlit run app/ablation_dashboard.py`.

**Bottom line.** All three pre-registered Track V rules pass. Whisper-small gains steeply up to 64 h
(46.6 → 35.9 → 30.1 WER), then only 0.6 more from the full 155.9 h pool, a gain the paired interval cannot
separate from zero. The scaling-law curve fitted on 4/16/64 h predicts the published RESPIN endpoint
(27.82 WER) within 0.1. Track M (IndicConformer, the model we ship) has not run yet; it is blocked on gated-checkpoint
access and a Linux NeMo environment.

## Setup

| | |
|---|---|
| Model | `openai/whisper-small` (244M), language forced to Telugu |
| Eval slice | 478 RESPIN test clips, up to 3 per speaker, all 160 speakers, 4 dialects (D1–D4) |
| Training pool | RESPIN `train_small`, check-audio clean: 155.89 h, 95,280 clips, 1,848 speakers |
| Rungs | Nested, dialect-balanced: 4 h (2,314 clips), 16 h (9,371), 64 h (38,527), full (95,280) |
| Compute | Every arm exactly 2,500 optimizer steps, effective batch 16 (8 × 2 accumulation), lr 1e-5, 250 warm-up steps then linear decay, bf16 |
| Selection | None: each arm's final weights are the arm; nothing is tuned on the slice |
| Statistics | 2,000-draw speaker-cluster bootstrap, stratified by dialect, same draws for every arm (paired contrasts) |

Each trained arm took 41 minutes, peaked at 6.3 GB of GPU memory (PyTorch allocation), and decoded the
slice in about 1 minute.

## Rules

| Rule | Claim | Measured | 95% CI | Verdict |
|---|---|---|---|---|
| V1 | More data helps, 4 h → 16 h | −10.70 WER | −12.28 … −9.11 | **PASS** |
| V2 | More data helps, 16 h → 64 h | −5.79 WER | −7.12 … −4.47 | **PASS** |
| V3 | Curve fitted on 4/16/64 h predicts the published endpoint (27.82 at 155.89 h, ± 2.0) | 27.92 predicted | 25.2 … 30.6 | **PASS** |

## WER by arm

| Arm | Hours | WER | 95% CI | D1 | D2 | D3 | D4 | Dialect gap (95% CI) |
|---|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 201.3 | 175.6–227.5 | 197.3 | 156.8 | 284.6 | 168.6 | 127.8 (63.6–221.4) |
| 4 h | 4.0 | 46.6 | 44.3–48.9 | 48.5 | 40.9 | 49.9 | 47.0 | 9.1 (4.6–15.6) |
| 16 h | 16.0 | 35.9 | 33.5–38.3 | 37.8 | 32.6 | 39.7 | 33.6 | 7.1 (3.3–14.4) |
| 64 h | 64.0 | 30.1 | 27.9–32.5 | 29.6 | 27.7 | 34.0 | 29.4 | 6.3 (2.6–13.4) |
| Full | 155.9 | 29.5 | 27.3–31.8 | 28.9 | 27.0 | 32.4 | 29.9 | 5.4 (2.0–11.8) |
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

## Scaling law

Fit of WER = a + c·h^−b on the 4/16/64 h arms: a = 23.3, c = 43.1, b = 0.44 (bootstrap 95% CI 0.23–0.68).
Prediction at 155.89 h: 27.9 (25.2–30.6), against the published 27.82.

- **Three points, three parameters.** The curve passes through all three exactly, so V3 is a weak test, and the
  wide b interval is the honest uncertainty.
- **The full arm is a direct check, held out of the fit.** At the same 2,500 steps it measured 29.5 (27.3–31.8),
  1.6 above the curve's 27.9 and inside both intervals. At 2,500 × 16 samples it sees under half of the full
  pool once, so a full-pool run is step-limited here. The published 27.82 likely trained longer.
- **Diminishing returns are real.** The gain per 4× of data halves at each step (10.7 → 5.8), and 64 h → full
  (2.4× more data) buys 0.6, consistent with "64 h captures most of the gain".

## Checks on the design itself

From the zero-shot IndicConformer CTC vs RNNT pair, before any training:

| Quantity | Plan | Slice | Full test set |
|---|---|---|---|
| Absolute WER half-width | ±2.3 | ±1.87 | ±0.93 |
| Per-dialect half-width | ±4.3 → ±3.7 | ±3.71 | ±1.85 |
| Paired contrast half-width | ±0.7–1.0 | ±0.61 | ±0.32 |
| Intra-speaker correlation ρ | 0.2–0.6 | – | 0.03 |

The Track V contrasts above have half-widths of 0.9–1.6, wider than this ±0.61 because fine-tuned arms disagree
more clip by clip than two decoders of one model. Contrasts under about 1 point (here 64 h → full) need the full
test set to resolve.

## Caveats

1. **Whisper is the validation track, not the product.** Even the full-pool Whisper-small (29.5) is worse than the
   zero-shot IndicConformer 600M (26.1) on the same slice. The decisions (M1–M6) rest on Track M.
2. **The 4 h arm memorises.** 2,500 steps at batch 16 is about 17 passes over 4 h; its training loss reached ~0.
   This is the cost of compute matching, and it biases the 4 h arm towards a worse WER (steeper curve).
3. **One seed per arm.** Seed-to-seed variance is not in the intervals.
4. **The gap trend is descriptive.** The dialect gap narrows at every rung (9.1 → 5.4), but the intervals overlap
   and no Track V rule tests it; M6 does for Track M.
5. **The RESPIN licence is unconfirmed**, so no fine-tuned weights, audio or transcripts are published; only
   aggregate numbers.

## Next

- Track M (M1–M6): needs access to `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large` for the local
  Hugging Face token, and AI4Bharat's NeMo fork in WSL2 or on a rented GPU; then `tools/nemo_finetune.py`.
- Re-decode the 64 h and full Whisper arms on the full test set to resolve the 0.6-point contrast.
