# ASR fine-tuning ablation

The question: how much does Telugu fine-tuning data help, and is the 64 h rung already most of the gain?
Pre-registered rules and every setting are in `configs/ablation.yaml`; the supervisor dashboard is
`app/ablation_dashboard.py`. Results so far: [ABLATION_RESULTS.md](ABLATION_RESULTS.md).

## Design

| Piece | Choice | Why |
|---|---|---|
| Eval slice | 478 clips: up to 3 per test speaker, all 160 speakers (one has only 1 clip) | Covers every speaker, decodes in minutes |
| Read-out | Paired contrasts (B − A) on identical clips, joint speaker bootstrap stratified by dialect | The speaker effect cancels, so contrasts are about 3× tighter than levels |
| Data rungs | 4 / 16 / 64 h, nested, dialect-balanced, from the check-audio-clean `train_small` (155.9 h) | 4× spacing clears the paired noise floor |
| Compute | Every rung trains exactly S = 2,500 steps at effective batch 16 | A 64 h rung costs what a 4 h rung costs |
| Length arm | 64 h at 4×S | Tells data-limited from step-limited (rule M3) |
| Confirmatory | Full pool at S | Tests the prior's "the full run buys little" claim (M5) |
| Track M | Telugu-only IndicConformer (NeMo) | The model we will ship |
| Track V | Whisper-small, the same ladder plus the full pool (held out of the fit) | Ungated; validates the extrapolation against the published RESPIN endpoint (27.82 WER at 155.89 h, ± 2.0) |

No arm is tuned or checkpoint-selected on the slice: each arm's final weights are the arm.

## Checked on existing data (zero-shot 600M CTC vs RNNT)

| Quantity | Plan | Slice | Full test |
|---|---|---|---|
| Absolute WER half-width | ±2.3 | ±1.87 | ±0.93 |
| Per-dialect half-width | ±4.3 → ±3.7 | ±3.71 | ±1.85 |
| Paired contrast half-width | ±0.7–1.0 | ±0.61 | ±0.32 |
| Intra-speaker ρ | 0.2–0.6 | — | 0.03 |

The contrast argument holds. The "precision is capped by speaker clusters" argument does not: with ρ ≈ 0.03,
clips are nearly independent, and the full test set halves the per-dialect interval. Any contrast smaller than
about 1 point (the 64 h → full gain is predicted at 0.7–0.9) should be confirmed on the full test set.

## Prior

Fitting WER = a + c·h^−b to the published IndicWav2Vec Telugu ladder (42.6/28.1/25.4/22.9 at 1/10/20/40 h)
gives b = 0.27 and places the 26.9 zero-shot at ~13 h-equivalent. It predicts a 5.8-point gain by 64 h and
0.9 more from 64 h to 98 h. The plan states b ≈ 0.32, 5.1 and 0.74. Rules M4 and M5 test the stated numbers
and show the refit beside them.

## Running

```powershell
telugu-asr ablation slice                 # data/ablation/slice_test.jsonl
telugu-asr ablation rungs                 # data/ablation/rung_{4h,16h,64h,full}.jsonl + rungs.json
telugu-asr ablation plan                  # grid, status, commands
telugu-asr ablation run-v --arm all       # Track V on the local GPU (~40 min per trained arm on an RTX 4070)
telugu-asr ablation nemo-plan --nemo-path models/indicconformer_stt_te_hybrid_rnnt_large.nemo
python tools/nemo_finetune.py runs/ablation/M/r4/job.json ...   # Track M, in the NeMo environment
telugu-asr ablation analyze               # runs/ablation/summary.{json,md}
streamlit run app/ablation_dashboard.py   # dashboard
```

Track M needs (1) access granted on the gated `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large` page for
the Hugging Face account this machine logs in with, and (2) AI4Bharat's NeMo fork in a Linux environment
(WSL2 or a rented GPU). `tools/nemo_finetune.py` has not been run yet.
