#!/usr/bin/env bash
# MT-side agglutination experiments E1-E8 (pre-registered in configs/mt_experiments.yaml).
#
# Prereqs: pip install -e ".[models,train]"; huggingface-cli login and accept the IndicTrans2 terms
#          (the ai4bharat/indictrans2-* repos are gated); data prepared as in docs/SETUP.md §5.
# Run stages in order:  scripts/run_mt_experiments.sh e1 e6 e2 base e8   (stages: e1 e6 e2 base e8 e4 e3 e5 prereg)
# CPU is enough for e1 e6 e2 base e8 e4 and the benchmarks; e3/e5 training wants a GPU.
set -euo pipefail

MODEL=${MODEL:-ai4bharat/indictrans2-indic-en-dist-200M}
TEACHER=${TEACHER:-ai4bharat/indictrans2-indic-en-1B}
D=${DATA:-data/mt}
RESPIN_TEST=${RESPIN_TEST:-data/manifests/respin_te_test.jsonl}
FLORES=$D/flores_devtest_te_en.jsonl      # mt-testset from FLORES-200 devtest tel_Telu / eng_Latn
IN22GEN=$D/in22_gen_te_en.jsonl           # mt-testset from IN22-Gen
IN22CONV=$D/in22_conv_te_en.jsonl         # mt-testset from IN22-Conv
ASR=$D/respin_test_asr_pairs.jsonl        # asr-pairs on RESPIN test (teacher pseudo-references)
TELUGU_CORPUS=${TELUGU_CORPUS:-$D/te_corpus.txt}   # Telugu text for vocabulary trimming / KD

run_stage() {
case "$1" in
e1)  # Tokenizer diagnostics per dialect (RESPIN test) and per benchmark
  telugu-asr tokstats --model-id "$MODEL" --input "$RESPIN_TEST" --input "$FLORES" --input "$IN22CONV" \
    --reference-group D1 --out-dir runs/E1
  ;;
e6)  # Morphology probe baseline (draft probe set, review pending)
  telugu-asr probe --model-id "$MODEL" --probes probes/morph_te.jsonl --out-dir runs/E6/base
  ;;
e2)  # Glossary suffix modes side by side (none = no glossary)
  telugu-asr probe --model-id "$MODEL" --probes probes/glossary_te.jsonl --glossary glossaries/probe_terms.tsv \
    --suffix-modes none,attach,separate,swallow --out-dir runs/E2
  ;;
base)  # Baseline translations every later comparison is paired against
  for t in flores in22gen in22conv asr; do
    case $t in flores) f=$FLORES;; in22gen) f=$IN22GEN;; in22conv) f=$IN22CONV;; asr) f=$ASR;; esac
    telugu-asr mt-eval --model-id "$MODEL" --test-set "$f" --out-dir "runs/base/$t"
  done
  ;;
e8)  # MT-input canonicalisation, paired against the baseline
  for t in asr flores; do
    case $t in asr) f=$ASR;; flores) f=$FLORES;; esac
    telugu-asr mt-eval --model-id "$MODEL" --test-set "$f" --canonicalize-nasals --rejoin-suffixes \
      --compare-to "runs/base/$t/hyps.jsonl" --out-dir "runs/E8/${t}_canon"
  done
  ;;
e4)  # Vocabulary trimming, then identical-output verification on every set
  telugu-asr trim-vocab --model-id "$MODEL" --corpus "$TELUGU_CORPUS" --corpus "$RESPIN_TEST" \
    --heldout "$IN22CONV" --out-dir models/it2-te-trim
  for t in flores in22conv asr; do
    case $t in flores) f=$FLORES;; in22conv) f=$IN22CONV;; asr) f=$ASR;; esac
    telugu-asr trim-verify --base-model "$MODEL" --trimmed-model models/it2-te-trim --input "$f" \
      --out "runs/E4/verify_$t.json" || true   # exit code 2 = not identical; recorded in the JSON
  done
  ;;
e3)  # LoRA + SentencePiece sampling (and the alpha=0 control), merge, evaluate, probe guard
  telugu-asr mt-train --config configs/finetune.yaml
  telugu-asr mt-train --config configs/finetune.yaml --set sampling_alpha=0 --set out_dir=runs/E3/lora_ctl
  telugu-asr merge-lora --base-model "$MODEL" --adapter runs/E3/lora/best --out-dir models/it2-e3
  telugu-asr merge-lora --base-model "$MODEL" --adapter runs/E3/lora_ctl/best --out-dir models/it2-e3-ctl
  for t in asr flores in22conv; do
    case $t in asr) f=$ASR;; flores) f=$FLORES;; in22conv) f=$IN22CONV;; esac
    telugu-asr mt-eval --model-id models/it2-e3 --test-set "$f" --compare-to "runs/base/$t/hyps.jsonl" \
      --out-dir "runs/E3/ft_$t"
  done
  telugu-asr mt-eval --model-id models/it2-e3-ctl --test-set "$ASR" --out-dir runs/E3/ctl_asr
  telugu-asr probe --model-id models/it2-e3 --probes probes/morph_te.jsonl \
    --compare-to runs/E6/base/probe.json --out-dir runs/E3/probe
  # Optional forgetting guard: telugu-asr soup --tuned-model models/it2-e3 --weight 0.5 --out-dir models/it2-e3-soup
  ;;
e5)  # Shallow-decoder student: KD data, training, CPU benchmark, quality, probe guard
  telugu-asr make-student --model-id "$MODEL" --decoder-layers "${DEC_LAYERS:-2}" --out-dir models/student
  telugu-asr distill-data --teacher-id "$TEACHER" --input "$TELUGU_CORPUS" --out "$D/kd_te_en.jsonl"
  telugu-asr mt-train --config configs/finetune.yaml --set model_id=models/student --set method=full \
    --set lr=5.0e-4 --set "train=[$D/kd_te_en.jsonl]" --set replay=null --set replay_ratio=0 \
    --set sampling_alpha=0 --set out_dir=runs/E5/student
  telugu-asr mt-bench --model-id "$MODEL" --input "$IN22CONV" --threads 4 --out runs/E5/bench_base.json
  telugu-asr mt-bench --model-id runs/E5/student/best --input "$IN22CONV" --threads 4 --out runs/E5/bench_student.json
  telugu-asr mt-eval --model-id runs/E5/student/best --test-set "$IN22GEN" \
    --compare-to runs/base/in22gen/hyps.jsonl --out-dir runs/E5/student_in22gen
  telugu-asr probe --model-id runs/E5/student/best --probes probes/morph_te.jsonl \
    --compare-to runs/E6/base/probe.json --out-dir runs/E5/probe
  ;;
prereg)
  telugu-asr prereg --config configs/mt_experiments.yaml --out runs/prereg.md
  ;;
*)
  sed -n '2,6p' "$0"
  ;;
esac
}

if [ "$#" -eq 0 ]; then run_stage help; fi
for stage in "$@"; do
  echo "== stage $stage" >&2
  run_stage "$stage"
done
