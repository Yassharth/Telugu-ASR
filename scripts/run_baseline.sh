#!/usr/bin/env bash
# WP1-WP3 pilot: zero-shot IndicConformer on RESPIN Telugu test, CTC vs RNNT, per-dialect report.
# Prereqs: pip install -e ".[models]"; huggingface-cli login (IndicConformer is gated);
#          respin.root in configs/data.yaml points at your RESPIN folder (see docs/SETUP.md §4).
set -euo pipefail
mkdir -p runs

telugu-asr prepare-respin --config configs/data.yaml
telugu-asr audit --train data/manifests/respin_te_train.jsonl --eval data/manifests/respin_te_test.jsonl \
  | tee runs/audit.json

for dec in ctc rnnt; do
  mkdir -p "runs/zs_${dec}_fp32"
  telugu-asr decode --manifest data/manifests/respin_te_test.jsonl \
    --out "runs/zs_${dec}_fp32/hyps.jsonl" --decoder "$dec"
  telugu-asr eval --manifest data/manifests/respin_te_test.jsonl \
    --hypotheses "runs/zs_${dec}_fp32/hyps.jsonl" --output-dir "runs/zs_${dec}_fp32/report"
done

# Paired comparison: does the decode head change per-dialect WER / disparity?
telugu-asr eval --manifest data/manifests/respin_te_test.jsonl \
  --hypotheses runs/zs_ctc_fp32/hyps.jsonl --compare-to runs/zs_rnnt_fp32/hyps.jsonl \
  --output-dir runs/ctc_vs_rnnt

# CAVEAT: IndicConformer's training data is undisclosed and >1,200 h of RESPIN were released via
# challenges, so these zero-shot numbers may include train/test overlap. Treat as a pilot.
