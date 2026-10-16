# Architecture

Edge-deployable Telugu speech → English/Hindi text, with dialect identification and a per-dialect
fairness audit. Evidence keys in brackets refer to the project audit docs listed in
[EVIDENCE.md](EVIDENCE.md).

## 1. Requirements → design response

| # | Requirement (project brief) | Design response | Status |
|---|---|---|---|
| 1 | Offline, edge devices | Cascade of two small open models; CPU INT8 path; no network calls at inference | Built; on-device latency/RAM **unmeasured** |
| 2 | Noisy input | VAD front-end; train-time noise + RIR augmentation (`audio/augment.py`) | Built; no Telugu noise ablation yet |
| 3 | Translated text output | IndicTrans2-Dist (te→en 200M, te→hi 320M) behind `SafeTranslator` | Built |
| 4 | Code-switching | Script segmentation, CMI, English-span exact-match metric | Measurement built; **model-side handling not solved** |
| 5 | All dialects, no loss | Dialect-ID head + per-dialect WER with speaker-cluster CIs + paired FP32/INT8, CTC/RNNT tests | Measurement built; "no loss" unverifiable until audited |
| 6 | Extensible dictionaries | Glossary TSV → sentinel protection → forced target term; ASR hotword export | Built; agglutination handling partial |

## 2. Pipeline

```mermaid
flowchart LR
    A[Audio file / mic<br/>any SR, any channels] --> B[audio.io<br/>16 kHz mono, validate]
    B --> C[audio.vad<br/>energy or Silero<br/>split > 20 s]
    C --> D[asr.IndicConformer<br/>CTC or RNNT head]
    B --> E[dialect.DialectHead<br/>log-mel → TDNN → ASP<br/>0.73M params]
    D --> F[text.normalize_for_mt<br/>NFC, digits, ZW policy]
    F --> G[text.placeholders.protect<br/>vars, tags, URLs]
    G --> H[text.glossary.apply<br/>domain terms → sentinels]
    H --> I[text.chunking<br/>≤ 256 tokens]
    I --> J[mt.IndicTrans2<br/>IndicProcessor + generate]
    J --> K[text.placeholders.restore<br/>verify, never drop]
    K --> L[PipelineResult JSON<br/>te text, translation,<br/>dialect, warnings, timings]
    E --> L
```

### Stage contracts

| Stage | Module | Input → Output | Edge cases handled |
|---|---|---|---|
| Load | `audio/io.py` | path → float32 mono 16 kHz | missing file, undecodable, empty, NaN/Inf, digital silence, < 0.1 s, multichannel, any SR |
| VAD | `audio/vad.py` | wav → `Segment[]` | no speech → empty result + warning; segments > `max_segment_s` split |
| ASR | `asr/indicconformer.py` | chunks → Telugu strings | empty chunk → `""`; count mismatch raises; NeMo return shapes normalised |
| Dialect | `dialect/model.py` | whole wav → (label, conf, probs) | no checkpoint → skipped with warning; low confidence → not reported |
| Normalize | `text/normalize.py` | str → str | two profiles: MT-safe vs scoring-only (never mixed) |
| Protect | `text/placeholders.py` | str → sentinel text + table | `{var}`, `{{var}}`, `%s`, `%(n)s`, tags, URLs, e-mails |
| Glossary | `text/glossary.py` | sentinel text → more sentinels | longest match, multi-word, known suffixes; missing target → source |
| Chunk | `text/chunking.py` | str → str[] | empty → `[]`; sentence → clause → word fallback; sentinels never split |
| MT | `mt/indictrans2.py` | str[] → str[] | empty strings skipped; truncation at 256; batch-size bound |
| Restore | `text/placeholders.py` | translation → final | dropped sentinels appended + warned; duplicates and hallucinated sentinels reported |

## 3. Component choices and why

### 3.1 Cascade, not end-to-end
Evidence is split. On Telugu dialectal read speech, an IndicWhisper + IndicMT cascade beat the best
fine-tuned Seamless E2E by 6.9 BLEU (24.0 vs 17.1) [TeluguST-46]. On code-switched Te–En speech, the
IndicTrans cascade lost to Seamless E2E by 11.12 BLEU (15.65 vs 26.77) and preserved only 8.9% of
English spans vs 54.3% [CoSTA]. The cascade is kept because (a) both stages have small,
permissively licensed checkpoints, (b) the Telugu transcript is itself a required, inspectable
output for the dialect audit, (c) each stage can be quantized and swapped independently.
**Known cost:** code-switch preservation. See suggestion #3 in the README.

### 3.2 ASR: IndicConformer (FastConformer encoder, hybrid CTC + RNNT)
- 600M multilingual (`ai4bharat/indic-conformer-600m-multilingual`, MIT, gated) for zero-shot
  baselines; Telugu-only NeMo checkpoint (parameter count not verified) for fine-tuning and INT8 work.
- Conformer-family encoders with CTC/TDT heads dominate the efficiency end of the Open ASR
  Leaderboard; Parakeet TDT 0.6B is 0.42 WER points behind the best speech-LLM at 8.1× RTFx
  (English only) [asr-architecture-audit].
- **Gap:** no RESPIN or IndicVoices Telugu WER has been retrieved for IndicConformer-600M; its
  card lists only Hindi 13.2 on Vaani-Benchmark [asr-architecture-audit].
- Decoder head is a config switch because CTC-vs-RNNT dialect disparity is research question WP2.

### 3.3 Dialect ID: decoupled head, not a dialect token in the transcript
Kumar et al. (Interspeech 2025) show text-prefix DID degrades ASR when the dialect guess is wrong;
their fused model reached 82.23% Telugu DID with WER 23.56 → 22.61 (figures from an earlier project
chat; the paper is not in the project knowledge base, so re-verify). The abstract-level figure in the
KB is 81.63% average DID over 8 languages / 33 dialects [scratch-vs-finetune].
This repo starts with the cheapest safe design: a separate 0.73M-param (729,796) x-vector-style head on
log-mel features. It can later feed adapters/codebooks into the encoder (Prabhu et al. codebooks:
up to 37% relative WER gain on seen accents, ~16% extra inference time) once the baseline audit
justifies the cost.
**Risk:** RESPIN has 1,848 train speakers; a DID head can learn speaker/channel. Splits must stay
speaker-disjoint (the trainer warns on overlap) and a speaker-shuffled control is recommended.

### 3.4 MT: IndicTrans2-Dist-200M (te→en), Indic-Indic-Dist-320M (te→hi)
Only candidate that is MIT, ~211M params, with community INT8 ONNX at 257 MB / <300 MB RAM
[translation-model-audit]. The 1.1B teacher scores 64.8 / 66.1 / 52.9 chrF++ te→en on
IN22-Gen / FLORES / IN22-Conv. **Gap:** no Telugu number exists for the distilled 200M model.
Every system loses 12–13 chrF++ from FLORES to conversational text, so spoken-style input, not
model choice, is the main MT risk [translation-model-audit].

### 3.5 Structural-token protection
`XPH<n>X` sentinels survive MT as Latin tokens (assumption to verify per model). Restoration is
tolerant of inserted spaces/case and **never drops content**: missing spans are appended and
warned. This also powers the glossary (restore value = target term instead of original).

## 4. Evaluation architecture (the research core)

```mermaid
flowchart TB
    M[manifest.jsonl<br/>id, audio, text, speaker,<br/>dialect D1–D4, dialect3] --> S
    H[hyps.jsonl from decode<br/>CTC/RNNT × FP32/INT8] --> S
    S[score per utterance<br/>EditCounts: S, D, I, N] --> W[WER / CER /<br/>CER-no-space / PS-WER v0]
    W --> F[fairness_report<br/>per-dialect corpus rate<br/>speaker-cluster bootstrap CI<br/>disparity max−min + CI]
    W --> P[paired_comparison<br/>Δ = B − A per dialect<br/>joint speaker resampling]
    F --> R[report.json + report.md]
    P --> R
```

Design rules enforced in code:
- Corpus-level rates (Σ errors / Σ ref words), never means of per-utterance WER.
- Missing hypotheses scored as full deletions and counted, never skipped.
- Bootstrap unit = speaker (RESPIN test: 160 speakers ≈ 40/dialect), so CIs are not overconfident.
- Disparity gets its own bootstrap CI; WP3's claim is about disparity change, not mean change.
- CER-without-spaces isolates agglutinative word-boundary choices (వరిలో vs వరి లో).
- PS-WER v0 forgives only listed benign variants (place-matched anusvara, arasunna, ఱ→ర, nukta,
  or identical lexicon phone strings). Vowel length is phonemic and never folded. Soft
  substitution is off by default because it would also discount genuine character slips.

## 5. Compression path

| Step | Tool in repo | Evidence | Status |
|---|---|---|---|
| Size accounting | `quant.dynamic.model_size_mb` | 600M ≈ 2.4 GB FP32 → ~600 MB INT8 (arithmetic) | Built |
| Dynamic INT8 (Linear only) | `quant.dynamic.quantize_linear_int8` | Community IndicConformer-600M INT8: 15.08 → 29.39 WER | Built; Telugu Δ unmeasured |
| Layer sensitivity | `quant.dynamic.sensitivity_scan` | Whisper INT8 needed last-layer projection + final norm in float | Built |
| Calibration set | `quant.calibration.stratified_calibration_set` | Random vs matched calibration: +2.47 WER (English) | Built |
| Distill → quantize | not yet | Recommended order from the project research | Planned (roadmap phase 7) |

`torch.ao.quantization` is deprecated upstream; migrating to `torchao` is on the suggestion list.

## 6. Repository layout

```
configs/            pipeline.yaml, eval.yaml, data.yaml
glossaries/         domain TSVs (example_agri.tsv)
scripts/            run_baseline.sh (zero-shot CTC vs RNNT per-dialect pilot)
src/telugu_asr/
  audio/            io, vad, augment
  asr/              protocol + IndicConformer (HF remote code, NeMo Telugu)
  dialect/          DialectHead model + trainer (balanced accuracy, confusion matrix)
  text/             normalize, codeswitch, placeholders, glossary, chunking
  mt/               SafeTranslator wrapper + IndicTrans2
  data/             manifest schema, RESPIN adapter, audit (hours, speakers, leakage)
  eval/             metrics, pswer, fairness, harness
  quant/            dynamic INT8, sensitivity scan, stratified calibration
  pipeline.py       orchestration with injected components
  cli.py            translate | prepare-respin | audit | decode | eval
tests/              48 model-free tests (fakes for ASR/MT) + architecture guards
tools/              build_graphs.py (code + model graphs), graph_viewer.html
```

## 7. Known gaps (do not smooth over)

1. No measured on-device latency, RAM or battery for any component.
2. No Telugu WER for IndicConformer-600M on RESPIN; zero-shot RESPIN numbers may be contaminated.
3. No Telugu chrF++ for IT2-Dist-200M, and no INT8 accuracy for it.
4. Code-switching: the cascade transliterates English into Telugu script at ASR time, so English
   is lost before MT. No Telugu–English code-switched training corpus beyond ~2.3 h (CoSTA test)
   and ~32 h (2020 Microsoft task) was found.
5. RESPIN is read speech, two domains (agriculture, finance); RESPIN-only models collapse out of
   domain (Whisper-small: 27.61 in-domain vs 44–72 WER elsewhere) [scratch-vs-finetune].
6. RESPIN licence unconfirmed; IndicConformer gated; check before redistributing weights.
7. `data/respin.py` follows the published RESPIN-S1.0 format (`meta_*.json`, per `respin_baselines/data_prep.py`) and Kaldi dirs; it has not been run on a real Telugu copy yet.
