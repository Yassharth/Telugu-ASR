# Roadmap

The original 8-phase plan (environment → v0 pipeline → fine-tuning tutorial → data → ASR fine-tune →
evaluate → MT adaptation → deploy) is kept, re-ordered around the dialect-fairness research question
and the edge constraint. Work packages WP1–WP5 are from the research proposal.

| Phase | Goal | Repo entry point | Exit criterion |
|---|---|---|---|
| 0. Setup | Env, gated model access, RESPIN on disk | `docs/SETUP.md` | `pytest` green; `telugu-asr --help` |
| 1. Data audit | Hours/speakers/sentences per dialect; leakage | `telugu-asr prepare-respin`, `audit` | Audit JSON committed to `runs/`; sentence-overlap rate known |
| 2. Same-scorer baseline (WP1) | Zero-shot IndicConformer on RESPIN test, per dialect, with CIs | `scripts/run_baseline.sh` | `report.md` with WER/CER/PS-WER per dialect |
| 3. Decode head + MT sanity (WP2) | CTC vs RNNT paired; sentinel survival through IT2 | `eval --compare-to`; MT smoke test | Paired Δ per dialect; sentinel survival % |
| 4. Dialect head | Train DID on RESPIN D1–D4 | `python -m telugu_asr.dialect.train` | Balanced accuracy + confusion matrix + speaker-shuffled control |
| 5. Fine-tune ASR | Telugu-only IndicConformer on RESPIN + spontaneous mix + noise aug | NeMo fork (outside this repo for now) | Beats phase 2 on RESPIN test **and** Kathbath-noisy / Vaani / IndicVoices |
| 6. Quantization audit (WP3) | FP32 vs INT8 per dialect, sensitivity scan, stratified calibration | `quant/`, `eval --compare-to` | Disparity Δ with CI; layer exclusion list |
| 7. Distill → quantize | 600M/1.2B teacher → small student, then INT8 | to build | Student within tolerance at ≤ target size |
| 8. Edge deploy | Export, measure latency/RAM on target device, app | to build | Measured RTF, peak RAM, model size on the real device |
| WP4 (parallel) | PS-WER validation | `eval/pswer.py` | ~100 human-rated variant pairs; rule-level agreement |
| WP5 (optional) | Code-switch test set + metric | `text/codeswitch.py`, `english_span_exact_match` | Labelled Te–En test set exists |
