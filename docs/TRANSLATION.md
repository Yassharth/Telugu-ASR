# Speech translation on the edge: Telugu speech → English and Hindi text

The ASR study ended with an edge model for Telugu transcription (see [EDGE.md](EDGE.md)). This stage adds
translation and turns it into a whole offline pipeline: Telugu speech → Telugu text → English text and Hindi
text, on an Android phone and a Raspberry Pi.

Everything below the "Pre-registered rules" heading was fixed on 2026-12-13, **before any translation was run**.
The rules live in [`configs/translation.yaml`](../configs/translation.yaml) and are checked by
`telugu-asr prereg --config configs/translation.yaml`.

## Contents

- [The pipeline](#the-pipeline)
- [Models](#models)
- [Evaluation data](#evaluation-data)
- [Systems compared](#systems-compared)
- [Pre-registered rules](#pre-registered-rules)
- [The edge MT build](#the-edge-mt-build)
- [Devices and the Android app](#devices-and-the-android-app)
- [Other parts of a whole pipeline](#other-parts-of-a-whole-pipeline)
- [Known limits before starting](#known-limits-before-starting)

## The pipeline

```
microphone or file → 16 kHz mono
  → Silero VAD (ONNX)                        segments of speech, at most 20 s
  → IndicConformer CTC, int8 (sherpa-onnx)   Telugu text per segment
  → text preprocessing (portable)            punctuation, digits, Telugu normaliser, tokenise,
                                             Telugu → Devanagari, language tags
  → SentencePiece BPE + fairseq dictionary   source ids
  → IndicTrans2 encoder (ONNX int8)          also emits the decoder's cross-attention keys/values
  → IndicTrans2 decoder (ONNX int8)          greedy or beam, with a key/value cache
  → text postprocessing (portable)           detokenise; Hindi stays Devanagari
  → English text, Hindi text
```

One runtime family runs everything: ONNX Runtime, which sherpa-onnx also uses. No PyTorch, no network.

The PyTorch cascade in `src/telugu_asr/pipeline.py` stays the reference implementation. It keeps the glossary
and placeholder protection (`SafeTranslator`), which the edge runner does not have in its first version.

## Models

| Direction | Model | Parameters | Licence | Snapshot |
|---|---|---|---|---|
| Telugu → English | `ai4bharat/indictrans2-indic-en-dist-200M` | 211.8M; 18 + 18 layers, d 512; source vocabulary 122,706; target 32,296, tied | MIT | `d66a2122ad` |
| Telugu → Hindi | `ai4bharat/indictrans2-indic-indic-dist-320M` | 320.9M; same encoder; untied 122,672-row output layer | MIT | `ffb7582b6d` |
| ASR | the Telugu edge release, or the zero-shot CTC head (rule T6) | about 120M (CTC only) | MIT weights; RESPIN terms for the fine-tune | see EDGE.md |

Both MT models use SentencePiece **BPE** (nmt_nfkc normalisation) and map each piece to an id through a fairseq
dictionary (`dict.SRC.json`, `dict.TGT.json`). IndicProcessor transliterates Telugu into Devanagari before
SentencePiece, so the encoder never sees Telugu code points. The 1.1B teachers are not used. They are gated, their
terms have not been accepted, and they are too large for the devices.

## Evaluation data

**FLEURS Telugu** (`google/fleurs`, `te_in`, CC BY 4.0). It is read speech of FLORES sentences, which are
n-way parallel. Joining on the FLORES sentence id gives a **human reference** for every clip: the `en_us` text
(any split) for English, the `hi_in` text for Hindi. RESPIN has no translations, so this is the first
measurement in the project against human translations rather than pseudo-references.

| Split | Clips | Sentences | Hours | English references | Hindi references |
|---|---|---|---|---|---|
| dev (`dev.tsv`) | 311 | 140 | 0.89 | 311 clips, 140 sentences | 265 clips, 118 sentences |
| test (`test.tsv`) | 472 | 302 | 1.45 | 472 clips, 302 sentences | 364 clips, 228 sentences |

- **dev** is used for every choice (rules T4–T6) and for engineering checks.
- **test** is decoded once, after the configuration is frozen in `pipeline.json` and committed (rule T7 and the
  final tables).
- te→hi is scored on the clips that have a Hindi reference only.
- Several speakers read each sentence, and their clips share a reference. The bootstrap therefore resamples
  **sentences** (FLEURS gives no speaker ids): 2,000 draws, 95% intervals, seed 13. Paired comparisons draw the
  same sentences for both systems.
- Metrics: **chrF++** (sacrebleu `CHRF(word_order=2)`, IndicTrans2's metric) is primary, BLEU secondary, both
  summed from per-sentence statistics inside each draw (`eval/mt_eval.py`). ASR is scored with the project's WER
  scorer.

A secondary, in-domain view uses the **RESPIN Telugu test slice** (478 clips). It has no translations, so it
measures **consistency**: chrF++ of MT(edge ASR output) against MT(gold transcript), per dialect. This shows
whether ASR errors damage the translation more in some dialects. It is report-only.

## Systems compared

All systems translate the same clips. "MT ref" is PyTorch fp32 with the official IndicProcessor, beam 5, the way
the model card runs it.

> **Clarified 2026-12-13, after the dev reference translations were generated and before any was scored.** "MT
> ref" is `tools/mt_reference.py`, run in the WSL MT environment: the published remote code unmodified,
> transformers 4.46.3, the compiled IndicTransToolkit 1.1.1, torch 2.6 on CUDA, `max_new_tokens=256`. The remote code imports `transformers.onnx`, which transformers 5 removed, and it indexes the key/value
> cache as tuples, which 4.57's `generate` no longer passes. 4.46.3 is the newest release it runs on unchanged.
> Each output file has a `.meta.json` with its settings and package versions.

| Id | Input to MT | MT | What it isolates |
|---|---|---|---|
| `gold-punct` | reference transcript as written (punctuated) | MT ref | MT ceiling |
| `gold-plain` | reference transcript as a perfect ASR would emit it: punctuation removed, `normalize_for_scoring` | MT ref | cost of missing punctuation |
| `asr-full` | off-the-shelf IndicConformer-te, RNNT, NeMo fp32 | MT ref | full-size cascade |
| `asr-edge` | edge ASR chosen by T6 (int8, ONNX) | MT ref | cost of the edge ASR |
| `edge` | edge ASR chosen by T6 | edge MT (ONNX int8, portable pre/postprocessing, decoding chosen by T5) | **the shipped pipeline** |
| `whisper` | audio | Whisper-small, `task=translate`, greedy | one-model baseline of similar size (te→en only, report-only) |

> **Clarified 2026-12-13, before any edge ASR or edge MT result was read.**
>
> - On FLEURS, every clip is one segment. Each clip is a single read sentence, so the VAD would only trim
>   silence. VAD compute is measured in the device benchmark (T8).
> - `asr-edge` and `edge` share one set of edge ASR transcripts. They come from the bundle's runner
>   (`telugu_asr.edge.pipeline eval`) with sherpa-onnx, as shipped.
> - T6 decodes both CTC heads with the same runtime (`tools/ctc_onnx.py`, onnxruntime int8, NeMo-identical
>   features), so the comparison is like for like.
> - T5's greedy and beam runs translate those edge ASR transcripts with the edge MT, at the precision chosen
>   by T4.

The decomposition `gold-punct → gold-plain → asr-full → asr-edge → edge` splits the loss from text to edge into
punctuation, ASR errors, the edge ASR and the edge MT. It mirrors the ASR report's "where the accuracy goes".

## Pre-registered rules

Fixed 2026-12-13, before any translation was run. Do not change a threshold after a result exists; add a dated
new version instead.

**Exactness** checks the edge build against the reference. The parity corpus is the FLEURS Telugu train and dev
transcripts plus the RESPIN Telugu dev-slice transcripts, never test.

| Rule | Claim | Pass if |
|---|---|---|
| T1 | The portable preprocessing (Python) gives the model the same source ids as official IndicProcessor 1.1.1 + IndicTransTokenizer | identical on **100%** of parity-corpus sentences, for both target tags |
| T1k | The Kotlin preprocessing and BPE do the same | identical on **100%** of the golden vectors exported from Python |
| T2 | The portable postprocessing gives the same text as `IndicProcessor.postprocess_batch` | identical on **≥ 99.5%** of FLEURS dev outputs, per target |
| T3 | The ONNX export (fp32) decodes like PyTorch | same greedy tokens on **≥ 99%** of FLEURS dev `gold-plain` sentences, per target |

*Clarified 2026-12-13, before T1 ran (threshold unchanged).* The official code numbers its `<ID n>` placeholders
in Python `set` order. That order changes with the hash seed and the Python version, so two runs of the official
package can themselves differ. For sentences where a pattern matches twice or more (about 1% of the parity
corpus), "identical" means identical after renumbering the placeholders by first appearance. Strict counts are
reported too.

**Choices**, all on FLEURS dev:

| Rule | Question | Decision |
|---|---|---|
| T4 | Does int8 cost the MT too much? | int8 ships for a model if chrF++(int8) − chrF++(ONNX fp32), greedy, on `gold-plain`, is **≥ −1.0**. Otherwise re-test once with the embeddings and output projection kept in fp32; if that also fails, that model ships fp16. |
| T5 | Is beam search worth its cost on a device? | beam 5 ships for a model only if it beats greedy by **≥ +0.5 chrF++** with the lower 95% bound above 0, on the edge ASR's output with edge MT. Otherwise greedy. |
| T6 | Which ASR feeds translation for general speech? | WER on FLEURS dev of the shipped RESPIN release (int8) against the zero-shot CTC head (int8). The zero-shot head replaces the release only if its WER is lower by **≥ 1.0 point**. The release is the default because it is already shipped and better in-domain. |

**Outcomes:**

| Rule | Claim | Pass if |
|---|---|---|
| T7 | The edge pipeline keeps most of the full-size cascade's quality | chrF++(`edge`) − chrF++(`asr-full`) **≥ −2.0** on FLEURS **test**, per target (point estimate; interval reported) |
| T8 | It keeps up with live speech on the devices | compute real-time factor of VAD + ASR + te→en + te→hi **≤ 1.0** on the Android phone and on the Raspberry Pi, 4 threads |
| T9 | It fits in memory | peak resident memory with the ASR and both MT models loaded and running **≤ 1.5 GB**, on each device |

**Trigger:**

| Id | Starts | If |
|---|---|---|
| P1 | a punctuation-restoration follow-up | chrF++(`gold-punct`) − chrF++(`gold-plain`) **≥ 2.0** on FLEURS dev, te→en |

**Report-only:** chrF++ and BLEU with intervals for every system on dev and test, the decomposition steps, the WER
of each ASR on FLEURS, bundle sizes, latency from the end of speech to the translation (p50, p90) per device, the
Whisper baseline, and RESPIN consistency per dialect.

## The edge MT build

**Export.** The encoder and decoder are exported through thin wrappers that reuse the PyTorch model's own modules.
The transformers generation code is not involved.

- `encoder.onnx`: `input_ids`, `attention_mask` → encoder states, plus every decoder layer's cross-attention keys
  and values (18 × 2). These are computed once per sentence instead of at every step.
- `decoder.onnx`: one token, the step index, the encoder mask, the cross-attention keys/values and the past
  self-attention keys/values (empty at step 0) → logits and the new self-attention keys/values. One graph serves
  every step, so no weights are duplicated.
- Parity: decoder logits against the PyTorch forward on the parity corpus (max absolute difference reported),
  then T3 on whole decodes.

**Quantisation.** ONNX Runtime dynamic int8 on MatMul and Gather, so the embeddings are int8 too. The Indic
source table alone is 29.7% of the te→en model. Rule T4 decides.

**Text processing.** `src/telugu_asr/edge/textproc.py` is a dependency-free reimplementation of what
IndicProcessor does for a Telugu source and English or Hindi targets:

1. punctuation normalisation
2. digit mapping and `<ID n>` placeholders for numerals, URLs and e-mails
3. the Indic NLP Telugu normaliser
4. trivial tokenisation
5. Telugu → Devanagari
6. language tags
7. on the way back: placeholder restoration, then Moses detokenisation for English or Indic detokenisation for Hindi

Its only dependency is `regex`. The original patterns rely on its Unicode `\w` and `\b`, which count combining
marks as word characters, and Java's `UNICODE_CHARACTER_CLASS` uses the same definition, so the code can be
mirrored line for line in Kotlin. The Moses detokeniser's character classes (IsAlpha, IsSc, CJK) are frozen from
sacremoses into `edge/unicode_tables.py` by `tools/gen_unicode_tables.py`, which also writes a JSON copy for the
app. The original's quirks are kept on purpose, because the model was trained on its output. The module docstring
lists them.

T1 and T2 compare against the official build in WSL (`tools/mt_reference.py`). The Windows venv has no C
compiler, so a faithful pure-Python port of `processor.pyx` (`telugu_asr.mt.indicproc`, with
indic-nlp-library-itt, sacremoses and regex) stands in for it there. That port is itself checked against the WSL
build on the parity corpus (`tools/mt_parity.py dump` / `compare`).

**Bundle.** `models/edge/translate-te/` (on D: behind the existing junction):

```
pipeline.json          frozen configuration: model hashes, quantisation, decoding, thresholds
vad/silero_vad.onnx
asr/                   the chosen CTC release (model.int8.onnx, tokens.txt)
mt-en/                 encoder.int8.onnx, decoder.int8.onnx, model.SRC, model.TGT, dict.SRC.json, dict.TGT.json
mt-hi/                 the same for te→hi
runner/                edge_translate.py and textproc.py (numpy, onnxruntime, sentencepiece, sherpa-onnx)
README.md, LICENCES.md
```

Expected size before measuring: about 180 MB ASR, 215 MB te→en and 330 MB te→hi in int8, 2 MB VAD.

## Devices and the Android app

**Raspberry Pi.** It runs the Python runner: `pip install onnxruntime sherpa-onnx sentencepiece numpy soundfile`,
then `python runner/edge_translate.py bench --bundle . --clips clips/ --threads 4 --out bench_pi.json`. The clips
are the FLEURS dev audio (CC BY 4.0, so they can travel with the bundle). The JSON holds per-stage times, the
real-time factor, latency percentiles and peak memory, for rules T8 and T9.

**Android demo app** (`android/`, Kotlin, arm64-v8a, minSdk 26):

- **Translate screen:** record, live VAD segments, the Telugu text, the English and Hindi translations,
  per-stage milliseconds, and a speak button that uses the phone's own text-to-speech (no model to ship).
- **Benchmark screen:** runs the same FLEURS dev clips and writes the same JSON as the Pi runner.
- ASR and VAD through the sherpa-onnx Android library. MT through onnxruntime-android. One ONNX Runtime copy in
  the APK, version pinned, shared by both.
- Text processing and BPE are written in Kotlin and checked against golden vectors from Python in plain JVM
  unit tests (rule T1k). No phone is needed for that.
- The models (about 730 MB) are not in the APK. They are pushed with `adb` into the app's files folder, and
  checked against the hashes in `pipeline.json` at start-up.

The toolchain (JDK 17, Android SDK command-line tools, Gradle) installs on D:.

## Other parts of a whole pipeline

- **Punctuation.** ASR emits none, but the MT was trained on punctuated sentences. `gold-punct` against
  `gold-plain` measures the cost, and trigger P1 decides whether a restoration model is worth its size.
- **Segmentation.** VAD segments are not sentences. Each FLEURS clip is a single sentence, so long-form
  segmentation is not measured here; a long-form test (concatenated dev clips) is a next step.
- **Numbers.** FLEURS writes numbers as digits and the ASR spells them out. That inflates WER but not
  necessarily chrF++. Examples will be shown.
- **Glossary and placeholders.** These stay in the PyTorch reference (`SafeTranslator`). Porting them to the
  edge runner is a next step.
- **Speech output.** The platform's text-to-speech covers English and Hindi on Android at no size cost. The Pi
  needs none for the measurements.
- **Dialects.** Covered by the RESPIN consistency view (report-only). FLEURS has no dialect labels.
- **Licences.** IndicTrans2 is MIT, so the derived ONNX files may be shared with attribution. FLEURS is CC BY 4.0,
  Silero VAD MIT, sherpa-onnx Apache-2.0 and ONNX Runtime MIT. The fine-tuned Telugu ASR stays private until the
  RESPIN terms are confirmed. A shareable bundle would use the zero-shot ASR head.

## Known limits before starting

1. FLEURS Telugu was translated from English, so the English references are the originals. The MT is scored on
   translationese source text.
2. FLEURS is read Wikipedia-style text, out of domain for the RESPIN fine-tune (agriculture and finance). That is
   why T6 exists.
3. IndicConformer's training data is undisclosed, so FLEURS overlap cannot be ruled out. IndicTrans2 does not
   train on FLORES, which is its evaluation set.
4. COMET is not used: chrF++ only, plus BLEU.
5. The device numbers come from one phone and one Raspberry Pi.
