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
| Length arm | 64 h at 4×S | Tells data-limited from step-limited (rules M3, V4) |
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
| Intra-speaker ρ, zero-shot model | 0.2–0.6 | 0.085 (0–0.195) | 0.042 (0.021–0.063) |
| Intra-speaker ρ, fine-tuned Whisper arms | 0.2–0.6 | 0.15–0.20 (0.05–0.28) | sealed |

The contrast argument holds. ρ depends on the model: the zero-shot model's clips are nearly independent, but
the fine-tuned arms' are not, so their contrasts are wider (0.9–1.6). τ, ρ and the design effect come from
`speaker_variance` in `ablation/analysis.py`. That is a positive-part moment estimator with pooled (shrunk)
within-speaker noise; it reports bootstrap intervals and how often τ² is truncated at 0. Details are in
[ABLATION_RESULTS.md](ABLATION_RESULTS.md#speaker-variance-τ-with-shrinkage). The test clips outside the slice
are sealed. A contrast the slice cannot resolve is read on the dev slice (rule V5) or reported as inconclusive.

## Slices

| Slice | Clips | Scheme | Use |
|---|---|---|---|
| Test (frozen) | 478, ≤ 3 per test speaker | Original global RNG, kept so no clip crosses the seal | Every rule except V5 |
| Sealed test | the other 1,748 | – | Nothing until a final configuration is chosen |
| Dev | all 1,438 dev clips, 80 speakers | Per-speaker seeds (sha256 of seed and speaker) | V5: contrasts below the test slice's resolution |

Both slices are pinned by a sha256 of their sorted ids in the config. `ablation slice` and `run-v` refuse a
draw or a file that does not match, and analysis rejects an arm decoded on a different hash.

## Prior

Fitting WER = a + c·h^−b to the published IndicWav2Vec Telugu ladder (42.6/28.1/25.4/22.9 at 1/10/20/40 h)
gives b = 0.27 and places the 26.9 zero-shot at ~13 h-equivalent. The plan states b ≈ 0.32, 5.1 by 64 h, and
0.74 for 64 h → 98 h. The full arm trains on 155.89 h, not 98 h. Re-derived there, the prior predicts 64 h → full
buys 1.56 points (stated b) or 1.82 (refit). Rules M4 and M5 test the stated numbers as pre-registered; M5b tests
the re-derived one. Each fit reports whether its floor was pinned at 0, and the bootstrap reports how often.

## Running

```powershell
telugu-asr ablation slice                 # data/ablation/slice_test.jsonl (checks the pinned hash)
telugu-asr ablation slice --which dev     # data/ablation/slice_dev.jsonl
telugu-asr ablation run-v --arm all --slice dev   # decode trained arms on the dev slice (no training)
telugu-asr ablation rungs                 # data/ablation/rung_{4h,16h,64h,full}.jsonl + rungs.json
telugu-asr ablation plan                  # grid, status, commands
telugu-asr ablation run-v --arm all       # Track V on the local GPU (~40 min per trained arm on an RTX 4070)
telugu-asr ablation nemo-plan --nemo-path models/indicconformer_stt_te_hybrid_rnnt_large.nemo
wsl -d Ubuntu-22.04 -- bash tools/run_nemo_queue.sh zs r4 r16 ...   # Track M (see below)
telugu-asr ablation analyze               # runs/ablation/summary.{json,md}
streamlit run app/ablation_dashboard.py   # dashboard
```

### Track M in WSL

Track M uses the gated checkpoint `ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large`. It runs in AI4Bharat's
NeMo fork (branch `nemo-v2`, NeMo 1.23), which needs Linux, so on this machine it runs in WSL2 (Ubuntu 22.04).

1. **One-time setup.** First, as root, install the build tools: `wsl -u root -- apt-get install -y build-essential
   python3-venv python3-dev git libsndfile1 ffmpeg sox`. Then run `bash tools/nemo_wsl_setup.sh` inside WSL. It:
   - clones the fork at a pinned commit and builds `~/nemo-env`;
   - builds `~/cuda-home`, which numba needs for the RNNT loss;
   - checks a GPU forward and backward pass of the RNNT loss.

   The script's header explains each version pin. Copy the `.nemo` checkpoint to
   `~/models/indicconformer_stt_te_hybrid_rnnt_large.nemo`.
2. **Optional local settings.** Put them in `tools/nemo_local.env`, which git ignores. For example,
   `NEMO_MODEL_DIR="/mnt/d/asr-models"` keeps each arm's ~0.5 GB `model.nemo` off a small C: drive. The small
   outputs (hyps, meta, logs) still go to `runs/ablation/M/<arm>/`.
3. **Run.** From the repo directory in Windows: `wsl -d Ubuntu-22.04 -- bash tools/run_nemo_queue.sh <arms...>`.
   - For each arm, the queue trains it (except zero-shot), decodes the test slice, then decodes the dev slice.
   - It logs to `runs/ablation/run_m_<arm>.log`, `run_m_<arm>_dev.log` and `run_m_queue.log`.
   - An arm that fails is logged and skipped, and its meta keeps `status: running`; the dashboard shows it as
     *interrupted*.
   - Rerun one arm with `bash tools/run_nemo_wsl.sh <arm>`. An arm whose meta says `done` is skipped unless you
     pass `--force`.

Speed on an RTX 4070 (12 GB) at effective batch 16 (micro-batch 8 × 2), with the RNNT loss in fp32 and the model
in bf16:
- The 4 h and 16 h rungs run at 0.35 s per step and peak at 9.6 GB.
- The 64 h and full rungs peak at 13.3–13.5 GB, above the card's memory. The Windows driver spills into shared
  system memory, and they ran at 0.46–1.47 s per step.
- Do not split the micro-batch to save memory. The encoder's convolution modules use BatchNorm
  (`conv_norm_type: batch_norm` in both the Telugu and Hindi checkpoints), so micro-batch 4 × 4 normalises over
  4 clips instead of 8. It is not equivalent to 8 × 2, and arms that are compared must share it. Every Track M arm,
  in both languages, uses 8 × 2.
- Decoding a slice takes 1.5–2 min.

## Follow-ups (added 2026-12-02)

Both were pre-registered before any of their arms ran.

**Telugu: learning-rate sweep and seeds (rules M10–M17 in `configs/ablation.yaml`).**
- *Learning-rate sweep.* At lr 1e-4, four times the steps made 4 h and 16 h worse, and 4 h was worse than
  zero-shot. The sweep repeats those arms at lr 3e-5 and 1e-5, each at S and 4×S. "Extra steps never help" survives
  only if M10–M13 all read DATA-LIMITED. "A little data hurts" survives only if neither M14 nor M15 passes.
- *Seeds.* 64 h and full are retrained with seeds 14 and 15 (M16, M17).
- Sweep and seed arms never enter the scaling fits.

**Hindi replication (`configs/ablation_hi.yaml`, results in `runs/ablation_hi`).**
- *Data.* The same ladder, budget and statistics on RESPIN Hindi:
  - test slice: 601 clips from 201 speakers;
  - dev slice: 1,539 clips from 100 speakers;
  - rungs: 4 / 16 / 64 h and a full pool of 128.5 h.
- *Models.* Track M is `ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large`; Track V is Whisper-small with the
  language set to Hindi.
- *Rules.* Each rule names the Telugu result it replicates and the verdict that result predicts. The analysis
  reports whether the prediction held.
- *Commands:*

```powershell
telugu-asr prepare-respin --config configs/data_hi.yaml --root "<RESPIN folder>"
telugu-asr check-audio --manifest data/manifests/respin_hi_train_small.jsonl --out runs/check_audio/hi_train_small.bad.jsonl `
    --write-clean data/manifests/respin_hi_train_small.clean.jsonl            # and the same for test and dev
telugu-asr ablation --config configs/ablation_hi.yaml slice                 # and: slice --which dev
telugu-asr ablation --config configs/ablation_hi.yaml rungs
telugu-asr ablation --config configs/ablation_hi.yaml nemo-plan
wsl -d Ubuntu-22.04 -- env NEMO_ROOT=runs/ablation_hi bash tools/run_nemo_queue.sh zs r4 r16 ...
telugu-asr ablation --config configs/ablation_hi.yaml run-v --arm all      # then: run-v --arm all --slice dev
telugu-asr ablation --config configs/ablation_hi.yaml analyze
```
