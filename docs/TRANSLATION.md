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
- [Dev-set decisions and the freeze](#dev-set-decisions-and-the-freeze-2026-12-13)
- [Results on FLEURS test](#results-on-fleurs-test-2026-12-13-decoded-once)
- [Devices](#devices)
- [Known limits before starting](#known-limits-before-starting)
- [Known limits found on the way](#known-limits-found-on-the-way)
- [Running it](#running-it)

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
asr/                   the chosen CTC release (model.int8.onnx, tokens.txt, export.json)
mt-en/                 encoder.int8.onnx, decoder.int8.onnx, model.SRC, dict.SRC.json, dict.TGT.json, mt.json
mt-hi/                 the same for te→hi
runner/                edge_translate.py, edge/ (textproc, mt, pipeline), requirements.txt
README.md, LICENCES.md
```

Expected size before measuring: about 180 MB ASR, 215 MB te→en and 330 MB te→hi in int8, 2 MB VAD. Measured:
186 MB ASR, 239 MB te→en, 334 MB te→hi and 0.6 MB VAD, 759 MB in all. `tools/build_bundle.py` hard-links the
large files from their release folders, so the bundle takes no extra disk space.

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

First build (2026-12-13): the release APK is 46 MB, arm64-v8a only, and Android Lint reports no errors. The build
machine has no emulator (Windows Hypervisor Platform is off), so the app has not run anywhere yet.

> **Clarification (2026-12-13, after the freeze, before any device ran).**
>
> **The bench command.** The runner reads clips from a manifest. `tools/bench_clips.py` hard-links the 311 dev
> clips into the bundle's `bench/` folder, unchanged (float32 WAV), and writes `bench/manifest.jsonl` with paths
> starting `BENCH/`. A device maps that prefix to wherever the bundle is, so the frozen runner needs no change:
>
> ```
> python runner/edge_translate.py bench --bundle . --verify --manifest bench/manifest.jsonl \
>   --path-map BENCH=$PWD/bench --threads 4 --device "Raspberry Pi 5, 8 GB" --out bench_pi.json
> ```
>
> **One ONNX Runtime copy is not possible.** sherpa-onnx 2.0.4 is the runner's version. Its shared Android
> library binds ONNX Runtime 1.28.2 through versioned symbols (`OrtGetApiBase@VERS_1.28.2`), and Maven Central has
> no `onnxruntime-android` 1.28.2, only 1.28.0 and 1.29.0. So the app uses two builds:
> - VAD and ASR use sherpa-onnx's build with ORT linked in (`sherpa-onnx-static-link-onnxruntime-2.0.4.aar`,
>   sha256-pinned). It exports no ORT symbols and needs no `libonnxruntime.so`, so it cannot clash with the other
>   copy.
> - MT uses `onnxruntime-android` 1.23.2, the Python runner's version.
>
> The second copy adds about 20 MB to the APK and its code pages to memory. T9 measures memory with both copies
> loaded, which only makes it stricter.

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

## Dev-set decisions and the freeze (2026-12-13)

Every choice below was made on FLEURS dev or on the parity corpus. FLEURS test had not been decoded. The frozen
configuration is [`configs/translate-te.pipeline.json`](../configs/translate-te.pipeline.json), a copy of the
bundle's `pipeline.json`, with every file's sha256.

| Rule | Result | Verdict | Consequence |
|---|---|---|---|
| T1 | identical source ids on 1,955 / 1,955 parity sentences, both tags (1,952 strictly, 3 after placeholder renumbering) | accepted | the portable preprocessing ships |
| T2 | identical final text on 622 / 622 (en) and 530 / 530 (hi) dev outputs | accepted | the portable postprocessing ships |
| T3 | ONNX fp32 greedy identical to PyTorch on 311 / 311 (en) and 265 / 265 (hi); max logit difference 6.6e-5 / 4.0e-5 | accepted | the export is exact |
| T4 | int8 − fp32: −0.12 chrF++ (−0.87 … +0.64) te→en, −0.11 (−0.91 … +0.69) te→hi | accepted | both directions ship int8 |
| T5-en | beam 5 − greedy on edge ASR output: +0.23 (−0.39 … +0.82) | rejected | te→en ships **greedy** |
| T5-hi | beam 5 − greedy: +0.73 (+0.23 … +1.24) | accepted | te→hi ships **beam 5** |
| T6 | FLEURS dev WER: RESPIN release 23.43, zero-shot head 22.29; margin +1.14 (+0.21 … +2.08) | accepted | the **zero-shot** CTC head ships |
| P1 | gold-punct − gold-plain: +2.93 (+2.05 … +3.85) te→en; +2.43 te→hi | triggered | the punctuation follow-up starts: pre-registered 2026-12-14 in [PUNCTUATION.md](PUNCTUATION.md) |

Report-only checks:
- **Beam search.** The edge beam search reproduces transformers 4.46.3's beam 5 on 311 / 311 and 265 / 265 dev
  sentences, from the same source ids.
- **int8 logits.** Under teacher forcing, int8 agrees with fp32's argmax at 96.6% (en) and 96.1% (hi) of steps.

**Dev, chrF++ (95% interval).** 311 clips and 140 sentences for te→en; 265 clips and 118 sentences for te→hi.

| System | te→en | te→hi |
|---|---|---|
| `gold-punct` (MT ceiling) | 66.2 (63.7–68.6) | 48.1 (45.3–50.8) |
| `gold-plain` | 63.3 (60.8–65.7) | 45.6 (43.1–48.0) |
| `asr-full` | 61.0 (58.7–63.2) | 44.6 (42.2–46.8) |
| `asr-edge` | 60.7 (58.4–62.9) | 44.1 (41.7–46.3) |
| **`edge`** | **60.3 (58.0–62.6)** | **44.5 (42.1–46.8)** |
| `whisper` | 21.6 (19.1–24.4) | — |

The decomposition, as paired steps:
- Missing punctuation costs 2.9 (te→en) and 2.4 (te→hi).
- ASR errors cost 2.3 and 1.0.
- The edge ASR costs 0.3 and 0.5 more than the full-size ASR.
- The edge MT costs 0.3 against the reference MT for te→en and gains 0.4 for te→hi; both intervals include 0.

Dev ASR WER:
- The edge head scores 22.29 on sherpa-onnx (CER 6.76) and 22.29 on onnxruntime.
- The full-size RNNT scores 21.17.

Whisper-small translates poorly from Telugu (BLEU 2.9). It often produces fluent English that is unrelated to the
source.

**VAD silence threshold (design choice, dev, not a rule).** Every FLEURS clip is one sentence. At sherpa-onnx's
default of 0.5 s of silence, the VAD cut 92 of 311 dev clips into more than one segment. At 0.8 s it cut 24, and
at 1.0 s it cut 12. A sentence cut in two translates worse, so the bundle waits for 1.0 s of silence. That costs
0.5 s of latency at the end of each segment.

**Desktop memory, before the devices.** A 12-clip smoke test peaked at 1,465 MB of resident memory, close to T9's
1,536 MB limit. The MT models alone peak at about 1,020 MB. Turning off ONNX Runtime's weight prepacking and memory
arena saved only 30 MB and ran 27% slower, so it is off. `Translator(low_memory=True)` keeps it available.

## Results on FLEURS test (2026-12-13, decoded once)

The test set was decoded once, after the freeze commit (`f2488ef`). One step failed: the reference te→hi MT on the
edge ASR transcripts hit a transient CUDA out-of-memory error. It was re-run with unchanged settings before any
test output had been scored. Nothing was tuned on test.

**T7 accepted.** On test, the edge pipeline is within 2.0 chrF++ of the full-size cascade:
- te→en: −1.19 (−1.86 … −0.59), 472 clips.
- te→hi: −0.71 (−1.19 … −0.20), 364 clips.

The edge pipeline is measurably worse than the full-size cascade, but by less than the pre-registered margin.

**Test, chrF++ (95% interval).** 472 clips and 302 sentences for te→en; 364 clips and 228 sentences for te→hi.

| System | te→en | BLEU | te→hi | BLEU |
|---|---|---|---|---|
| `gold-punct` (MT ceiling) | 64.1 (62.3–65.7) | 41.4 | 47.3 (45.4–49.2) | 23.4 |
| `gold-plain` | 59.7 (58.1–61.2) | 33.2 | 44.8 (43.1–46.5) | 19.0 |
| `asr-full` (full-size cascade) | 56.8 (55.1–58.4) | 30.2 | 42.5 (40.8–44.2) | 17.0 |
| `asr-edge` | 56.5 (54.9–58.1) | 30.0 | 42.1 (40.4–43.8) | 16.8 |
| **`edge` (shipped)** | **55.6 (53.8–57.1)** | **28.4** | **41.8 (40.2–43.4)** | **16.2** |
| `whisper` (Whisper-small, translate) | 20.4 (18.8–22.2) | 2.2 | — | — |

**Where the chrF++ goes** (paired steps, test):

| Step | te→en | te→hi |
|---|---|---|
| Missing punctuation (gold-plain − gold-punct) | −4.4 (−5.3 … −3.5) | −2.5 (−3.1 … −1.8) |
| ASR errors, full-size RNNT (asr-full − gold-plain) | −2.9 (−3.6 … −2.2) | −2.3 (−3.0 … −1.7) |
| Edge ASR instead of full-size (asr-edge − asr-full) | −0.2 (−0.6 … +0.2) | −0.4 (−0.8 … −0.0) |
| Edge MT instead of the reference MT (edge − asr-edge) | −1.0 (−1.6 … −0.4) | −0.3 (−0.7 … +0.2) |

Reading the decomposition:
- **The largest cost is the lack of punctuation**, not the edge build. ASR output has no punctuation, and IndicTrans2
  was trained on punctuated text. That is P1's question.
- ASR errors come second.
- The edge build costs about 1 chrF++ for te→en, mostly in the MT. te→en runs greedy (T5-en kept greedy on dev),
  in int8, against the reference's beam 5 in fp32. On dev the same step cost only −0.3 with an interval through
  0, so this is the one place where test is clearly less kind than dev.

**ASR on test, WER (CER).**
- Edge head on sherpa-onnx: 23.04 (7.86).
- Full-size RNNT: 21.99 (7.65).
- Difference: +1.05 (+0.37 … +1.68).

**Whisper-small.** Its translate task does not handle Telugu (BLEU 2.2). It is a reference point, not a contender.

**RESPIN consistency (report-only).** The edge pipeline translates RESPIN test-slice speech, and the result is
scored against the reference MT's translation of the human transcript. The pseudo-references:
- te→en: 66.4 chrF++ (64.4–68.4). Dialects D1 71.8, D2 68.0, D3 60.2, D4 65.3.
- te→hi: 69.3 (67.2–71.5). D1 74.0, D2 68.6, D3 68.1, D4 66.1.

D3 is the weakest dialect for te→en, as it is for ASR in the main study. These are agreement with a machine
translation, not quality against human references.

## Devices

**Desktop** (i7-14700K, WSL2, 4 threads, all 311 dev clips, frozen bundle; `runs/translation/devices/bench_desktop.json`):

| Real-time factor | VAD | ASR | MT te→en | MT te→hi | Total |
|---|---|---|---|---|---|
| | 0.004 | 0.015 | 0.013 | 0.047 | **0.079** |

- Latency from the end of a segment to both translations: 0.71 s at p50, 1.17 s at p90 and 2.25 s at most.
- Peak resident memory: 1,480 MB.
- te→hi beam 5 is 60% of the compute. Phones and Pis are 5 to 15 times slower than this desktop per thread, so T8 has
  room. **T9 is tight**: 56 MB of headroom on x86, and ARM builds of ONNX Runtime use memory differently.

**Raspberry Pi and Android: pending** (T8, T9). Instructions are in the next section.

**Kotlin port (rule T1k): accepted.** The Kotlin text processing and SentencePiece BPE reproduce the Python edge
code on all 3,910 golden vectors (`runs/translation/parity/kotlin.json`), run in plain JVM unit tests. The Kotlin
postprocessing reproduces all 1,152 reference outputs. The app repeats the same check on the phone (Self-test),
where the regexes run on Android's ICU engine.

**The whole Kotlin MT against the Python runner (report-only).** The Kotlin `Translator` covers text processing,
BPE, ONNX Runtime and greedy/beam search. It ran on the JVM with ONNX Runtime 1.23.2, on all 311 dev edge ASR
transcripts, using the frozen int8 models and decoding (`runs/translation/parity/kotlin_mt.json`):
- te→en greedy: 311 / 311 identical.
- te→hi beam 5: 311 / 311 identical.

The float32 log-softmax caveat in `Search.kt` changed no output here. On the JVM, Kotlin is slower than Python:
215 and 638 ms per sentence, against about 130 and 460 ms. Most of the gap is copying the logits and the beam
cache between Java and native memory each step. The phone bench will show whether that matters there.

## Known limits before starting

1. FLEURS Telugu was translated from English, so the English references are the originals. The MT is scored on
   translationese source text.
2. FLEURS is read Wikipedia-style text, out of domain for the RESPIN fine-tune (agriculture and finance). That is
   why T6 exists.
3. IndicConformer's training data is undisclosed, so FLEURS overlap cannot be ruled out. IndicTrans2 does not
   train on FLORES, which is its evaluation set.
4. COMET is not used: chrF++ only, plus BLEU.
5. The device numbers come from one phone and one Raspberry Pi.

## Known limits found on the way

1. **VAD segmentation.** At the frozen 1.0 s silence threshold, 12 of 311 single-sentence dev clips are still cut
   in two. A sentence cut in two translates worse. Long-form speech, where segments and sentences diverge more,
   is not measured.
2. **No punctuation.** Missing punctuation costs more than the whole edge build: 4.4 chrF++ te→en and 2.5 te→hi
   on test (P1).
3. **Device floating point.** Outputs on ARM can differ from the desktop in rare near-ties, because ONNX Runtime's
   kernels differ by CPU. The app's Eval writes outputs that can be compared with
   `runs/translation/dev/edge_dev.jsonl`.
4. **Two ONNX Runtime copies on Android** (see the clarification under "Devices and the Android app").

## Running it

**Desktop or Raspberry Pi** (Python 3.10+, 64-bit OS; the bundle is `models/edge/translate-te`, 759 MB plus
206 MB of bench clips):

```
pip install -r runner/requirements.txt
python runner/edge_translate.py translate --bundle . my_telugu.wav         # VAD -> ASR -> en + hi
python runner/edge_translate.py bench --bundle . --verify --manifest bench/manifest.jsonl \
  --path-map BENCH=$PWD/bench --threads 4 --device "Raspberry Pi 5, 8 GB" --out bench_pi.json
```

Copy `bench_pi.json` back to `runs/translation/devices/`. `telugu-asr prereg --config configs/translation.yaml`
then decides T8 and T9 for the Pi.

**Android** (arm64 phone, Android 8+; build on Windows with JDK 17 and the Android SDK):

```
cd android
gradlew :core:test                      # rule T1k on the JVM; no SDK needed
gradlew :app:assembleRelease            # needs the SDK (platform 35, build-tools 35)
adb install app/build/outputs/apk/release/app-release.apk
adb push ../models/edge/translate-te /sdcard/Android/data/teluguasr.app/files/
```

Open the app once before pushing, so that Android creates its files folder. In the app:
- **Load** checks every file's sha256 against `pipeline.json`, then loads the models.
- **Record** translates live speech.
- **Self-test** runs the golden vectors on the phone.
- **Eval dev** runs the bench clips one clip per segment.
- **Benchmark** runs the T8/T9 measurement. Start it from a fresh app start, so that load time and peak memory
  are measured cold.

Fetch the results:

```
adb pull /sdcard/Android/data/teluguasr.app/files/bench_android.json ../runs/translation/devices/
adb pull /sdcard/Android/data/teluguasr.app/files/selftest_android.json ../runs/translation/devices/
adb pull /sdcard/Android/data/teluguasr.app/files/eval_android.jsonl ../runs/translation/devices/
```
