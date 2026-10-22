# Architecture

Edge-deployable Telugu speech → English/Hindi text, with dialect identification and a per-dialect
fairness audit. Evidence keys in brackets refer to the project audit docs listed in
[EVIDENCE.md](EVIDENCE.md).

## 1. Requirements → design response

| # | Requirement (project brief) | Design response | Status |
|---|---|---|---|
| 1 | Offline, edge devices | Cascade of two small open models; CPU INT8 path; no network calls at inference; MT vocabulary trimming (E4) and shallow-decoder student (E5) tooling | Built; on-device latency/RAM **unmeasured** |
| 2 | Noisy input | VAD front-end; train-time noise + RIR augmentation (`audio/augment.py`); MT fine-tuning on ASR hypotheses with SentencePiece sampling (E3) | Built; no Telugu noise ablation yet |
| 3 | Translated text output | IndicTrans2-Dist (te→en 200M, te→hi 320M) behind `SafeTranslator` | Built |
| 4 | Code-switching | Script segmentation, CMI, English-span exact-match metric; intra-word code-mix probes (బ్యాంకులో); Latin-source preservation in `mt-eval` | Measurement built; **model-side handling not solved** |
| 5 | All dialects, no loss | Dialect-ID head + per-dialect WER with speaker-cluster CIs + paired FP32/INT8, CTC/RNNT tests; per-dialect MT chrF++ gap with CI, tokenizer fertility per dialect (E1), dialect verb-form probes | Measurement built; "no loss" unverifiable until audited |
| 6 | Extensible dictionaries | Glossary TSV → sentinel protection → forced target term; ASR hotword export; suffix-preserving sentinels, oblique/plural stem variants, sandhi variant column | Built; suffix handling is research variable E2 |

## 2. Pipeline

```mermaid
flowchart LR
    A[Audio file / mic<br/>any SR, any channels] --> B[audio.io<br/>16 kHz mono, validate]
    B --> C[audio.vad<br/>energy or Silero<br/>split > 20 s]
    C --> D[asr.IndicConformer<br/>CTC or RNNT head]
    B --> E[dialect.DialectHead<br/>log-mel → TDNN → ASP<br/>0.73M params]
    D --> F[text.normalize_for_mt<br/>NFC, digits, ZW policy]
    F --> F2[text.canonicalize_for_mt<br/>optional, E8:<br/>nasals, rejoin suffixes]
    F2 --> G[text.placeholders.protect<br/>vars, tags, URLs]
    G --> H[text.glossary.apply<br/>terms → sentinels<br/>suffix mode E2]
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
| Normalize | `text/normalize.py` | str → str | two profiles: MT-safe vs scoring-only (never mixed); danda → `". "` so IndicProcessor's URL regex does not swallow `వరి.ఇది`; optional MT-only canonicalisation (E8) never touches the reported transcript |
| Protect | `text/placeholders.py` | str → sentinel text + table | `{var}`, `{{var}}`, `%s`, `%(n)s`, tags, URLs, e-mails |
| Glossary | `text/glossary.py` | sentinel text → more sentinels | longest match, multi-word; stem + known suffix with `suffix_mode` attach / separate / swallow; generated oblique/plural stems (పొలాల్లో, స్నేహితునికి) and explicit sandhi variants (ఇంట్లో); insensitive to nasal spelling, ZWJ/ZWNJ and stuck punctuation; missing target → source |
| Chunk | `text/chunking.py` | str → str[] | empty → `[]`; sentence → clause → word fallback; sentinels never split |
| MT | `mt/indictrans2.py` | str[] → str[] | empty strings skipped; truncation at 256; batch-size bound; token counting uses a separate non-inference IndicProcessor so placeholder maps stay aligned; a failed batch drains its own maps |
| Restore | `text/placeholders.py` | translation → final | dropped sentinels appended + warned; duplicates and hallucinated sentinels reported |

`SafeTranslator.translate_many` runs the protect → glossary → chunk steps per text and sends every
chunk of every text through one `translate_batch` call; `translate` is the one-text case.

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
IN22-Gen / FLORES / IN22-Conv; the distilled 200M model scores 63.0 on IN22-Gen (−1.8, against a
−0.9 average distillation loss for Indic→En) [agglutination-mt-research]. **Gap:** IT2-Dist
FLORES and IN22-Conv Telugu rows (IT2 Appendix D, Tables 52–53) were not retrieved.
Every system loses 12–13 chrF++ from FLORES to conversational text, so spoken-style input, not
model choice, is the main MT risk [translation-model-audit].

Shape of the te→en model (config.json): 18 encoder + 18 decoder layers, d = 512, FFN 2048, 8 heads,
122,706-entry Indic source vocabulary, 32,296-entry English target vocabulary with tied input/output
embeddings, 211.78M parameters of which 37.5% are embeddings (the Indic source table alone is 29.7%).
The te→hi model has an untied 122,672-row output layer; its size is 320.86M by config vs "about 350M"
in the IT2 paper (unreconciled) [agglutination-mt-research].

### 3.5 Structural-token protection
`XPH<n>X` sentinels survive MT as Latin tokens (assumption to verify per model). Restoration is
tolerant of inserted spaces/case and **never drops content**: missing spans are appended and
warned. This also powers the glossary (restore value = target term instead of original).

### 3.6 Agglutination: an encoder-side problem in this cascade
In te→en and te→hi the MT *encoder* reads agglutinative Telugu and the decoder writes English or
Hindi, so morphology costs encoder sequence length (paid once, in parallel) rather than decoder
steps (paid per output token, the CPU latency driver at batch 1). IndicProcessor transliterates
Telugu to Devanagari before SentencePiece, so the encoder sees Devanagari pieces shared with
Hindi/Marathi; every tokenizer statistic and the vocabulary trimming run on that processed text.

| Component | te→en | te→hi | en→te | Cost of finer units |
|---|---|---|---|---|
| ASR output (CTC/RNNT) | Telugu emitted | Telugu emitted | — | RNNT: more emission steps; CTC: same frame count, more word-boundary variance (వరిలో vs వరి లో) |
| MT encoder | **Telugu** | **Telugu** | English | longer source, parallel; 256-position limit |
| MT decoder | English | Hindi | **Telugu** | more sequential steps: not edge-viable for byte/char units |

The research report [agglutination-mt-research] ranked retrofit changes on IT2-Dist before any
retraining. Each one is implemented as a command with a pre-registered success criterion
(`configs/mt_experiments.yaml`, checked by `telugu-asr prereg`); none changes the default pipeline
output until its criterion passes.

| Exp | What it tests | Command(s) | Pre-registered criterion | Default |
|---|---|---|---|---|
| E1 | Tokenizer fertility, mid-akshara cuts, stem\|suffix alignment, stem inconsistency per dialect/benchmark | `tokstats` | report; triggers E7 if stem inconsistency > 15% or any dialect > 1.10× D1 pieces/word | — |
| E2 | Glossary sentinel keeps the case suffix (attach / separate) vs swallows it | `probe --glossary` | stem-only mode ≥ +10 case-accuracy points, chrF++ ≥ −0.3 vs swallow | `attach` |
| E2b | Switch default to `separate` | `probe --glossary` | ≥ +5 case points vs attach, chrF++ ≥ −0.3, sentinel survival ≥ −2 | proposal |
| E3 | LoRA fine-tune with SentencePiece sampling on conversational + ASR-noised Telugu, replay | `distill-data`, `asr-pairs`, `mt-train`, `merge-lora`, `soup` | ≥ +1.0 chrF++ on ASR input; ≥ −0.5 on FLORES; dialect gap not widened > 1.0; E6 guard | off |
| E4 | Source-vocabulary trimming | `trim-vocab`, `trim-verify` | 100% identical translations on every set | off |
| E5 | 18-2 / 18-4 deep-encoder/shallow-decoder student with sequence-level KD | `make-student`, `distill-data`, `mt-train`, `mt-bench` | ≥ 1.5× CPU speedup at batch 1; ≥ −1.0 chrF++ IN22-Gen; E6 guard | off |
| E6 | Morphology probe baseline (draft, review pending) | `probe` | baseline; guard: no category drops > 5 points | — |
| E7 | Morphology/grapheme-aware tokenizer + re-distillation | not implemented | starts only if an E1 trigger fires | — |
| E8 | MT-input canonicalisation (nasals, rejoin detached suffixes) | `mt-eval --canonicalize-nasals --rejoin-suffixes` | ≥ +0.3 chrF++ on ASR input; no dialect < −0.5; FLORES ≥ −0.2 | off |

Not pursued (report §10c): byte/char decoders for Telugu targets, byte-level encoders (≈7.6× longer
input, past the 256-position limit after ~12 words), BLT/H-Net/CANINE-style models (need
pretraining), segmental or latent-morphology decoders for te→en (the target is not agglutinative),
and full sandhi splitting at inference (80–89% accuracy on tiny test sets).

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
  substitution is off by default because it would also discount genuine character slips. The
  nasal rule lives in `text/orthography.py` and is shared with the MT canonicalisation (E8).

The MT side follows the same rules (`eval/mt_eval.py`): chrF++ and BLEU are summed from sacrebleu's
per-sentence sufficient statistics inside every bootstrap draw (exact corpus scores), clusters are
speakers when the test set has them, the per-dialect chrF++ gap has its own CI, and paired
comparisons draw the same clusters for both systems.

## 5. Compression path

| Step | Tool in repo | Evidence | Status |
|---|---|---|---|
| Size accounting | `quant.dynamic.model_size_mb` | 600M ≈ 2.4 GB FP32 → ~600 MB INT8 (arithmetic) | Built |
| Dynamic INT8 (Linear only) | `quant.dynamic.quantize_linear_int8` | Community IndicConformer-600M INT8: 15.08 → 29.39 WER | Built; Telugu Δ unmeasured |
| Layer sensitivity | `quant.dynamic.sensitivity_scan` | Whisper INT8 needed last-layer projection + final norm in float | Built |
| Calibration set | `quant.calibration.stratified_calibration_set` | Random vs matched calibration: +2.47 WER (English) | Built |
| MT vocabulary trimming (E4) | `mt.vocab_trim`, `trim-vocab` | Indic source table = 29.7% of IT2-Dist-200M | Built; savings unmeasured |
| MT shallow decoder (E5) | `mt.student`, `make-student`, `mt-train`, `mt-bench` | 12-1 vs 6-6: 2.7–2.9× at batch 1 (GPU, with KD) [agglutination-mt-research] | Built; untrained |
| Distill → quantize (ASR) | not yet | Recommended order from the project research | Planned (roadmap phase 7) |

`torch.ao.quantization` is deprecated upstream; migrating to `torchao` is on the suggestion list.

## 6. Repository layout

```
configs/            pipeline.yaml, eval.yaml, data.yaml, finetune.yaml, mt_experiments.yaml (pre-registration)
glossaries/         domain TSVs (example_agri.tsv, probe_terms.tsv for E2)
probes/             morph_te.jsonl (E6, 292 items), glossary_te.jsonl (E2, 24 items) - generated, review pending
scripts/            run_baseline.sh (ASR pilot), run_mt_experiments.sh (E1-E8 stages)
src/telugu_asr/
  audio/            io, vad, augment
  asr/              protocol + IndicConformer (HF remote code, NeMo Telugu)
  dialect/          DialectHead model + trainer (balanced accuracy, confusion matrix)
  text/             normalize, orthography, akshara, codeswitch, placeholders, glossary, chunking
  mt/               SafeTranslator, IndicTrans2, it2 (source encoding + sampling), vocab_trim, student, train, bench
  data/             manifest schema, RESPIN adapter, audit (hours, speakers, leakage)
  eval/             metrics, pswer, fairness, harness, tokstats, probes, mt_eval, prereg
  quant/            dynamic INT8, sensitivity scan, stratified calibration
  pipeline.py       orchestration with injected components
  cli.py            translate | prepare-respin | audit | decode | eval  (+ MT commands from cli_mt.py)
tests/              198 tests (fakes for ASR/MT, tiny SentencePiece and M2M100 models) + architecture guards
tools/              build_graphs.py (code + model graphs), graph_viewer.html, make_probes.py, check_it2_tooling.py
```

## 7. Known gaps (do not smooth over)

1. No measured on-device latency, RAM or battery for any component.
2. No Telugu WER for IndicConformer-600M on RESPIN; zero-shot RESPIN numbers may be contaminated.
3. IT2-Dist-200M Telugu: only IN22-Gen te→en (63.0 chrF++) is known; no FLORES / IN22-Conv row and
   no INT8 accuracy.
4. Code-switching: the cascade transliterates English into Telugu script at ASR time, so English
   is lost before MT. No Telugu–English code-switched training corpus beyond ~2.3 h (CoSTA test)
   and ~32 h (2020 Microsoft task) was found.
5. RESPIN is read speech, two domains (agriculture, finance); RESPIN-only models collapse out of
   domain (Whisper-small: 27.61 in-domain vs 44–72 WER elsewhere) [scratch-vs-finetune].
6. RESPIN licence unconfirmed; IndicConformer and the IndicTrans2 repos are gated; check before
   redistributing weights.
7. `data/respin.py` follows the published RESPIN-S1.0 format (`meta_*.json`, per `respin_baselines/data_prep.py`) and Kaldi dirs; it has not been run on a real Telugu copy yet.
8. The MT experiment tooling has been run against fakes, tiny SentencePiece models, a tiny M2M100
   and IndicTrans2's own model code with a tiny random config (`tools/check_it2_tooling.py`:
   trimming, untied save/reload and the student are bit-exact), but not against real IT2 weights,
   which are gated and were not downloaded here. Under transformers 5 the 2024 IndicTrans2 code
   cannot `save_pretrained` a tied model (shared-tensor error) and loads with its sinusoidal
   position tables uninitialised (NaN logits); `save_pretrained_untied` and
   `repair_sinusoidal_positions` (run on every load) handle both. Re-run the check script with the
   snapshot you download.
9. The probe sets are drafts written without native-speaker review; dialect forms (D2 -ినాడు,
   D3 -ిండు, D4 ఏటి/సేత్తన్న-) are textbook features, not validated with speakers.
10. RESPIN has no English translations: the ASR-input set pairs ASR hypotheses with teacher
    translations of the gold transcripts (pseudo-references), so E3/E8 measure robustness relative
    to the 1.1B teacher on clean text, not translation quality against human references.
11. No evidence links Telugu dialect morphology to MT quality; E1's per-dialect fertility and the
    dialect probes are proxies [agglutination-mt-research].
