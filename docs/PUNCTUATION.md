# Punctuation for the edge translation pipeline

Started 2026-12-14 by trigger P1 of the translation stage ([TRANSLATION.md](TRANSLATION.md)). The rules are in
`configs/punctuation.yaml`, written before any punctuation was restored on any FLEURS split. Version 2 (same day)
withdraws the base model's edge build and pre-registers a fine-tuned model; see [section 9](#version-2-a-fine-tuned-restorer).

**Outcome (2026-12-14): nothing ships.** The pipeline stays `translate-te-v1`, which has no punctuation stage. The
fine-tuned restorer recovers more than half of the punctuation cost on fresh text. In the shipped pipeline it
gains +0.76 chrF++ into English, short of the pre-registered +1.0 with a lower bound above 0. See
[section 10](#version-2-results-2026-12-14).

## Contents

1. [The question](#the-question)
2. [What exists](#what-exists)
3. [Systems compared](#systems-compared)
4. [Pre-registered rules](#pre-registered-rules)
5. [The edge build](#the-edge-build)
6. [Procedure](#procedure)
7. [Known limits before starting](#known-limits-before-starting)
8. [Results on dev text (2026-12-14)](#results-on-dev-text-2026-12-14)
9. [Version 2: a fine-tuned restorer](#version-2-a-fine-tuned-restorer)
10. [Version 2 results (2026-12-14)](#version-2-results-2026-12-14)

## The question

The ASR writes no punctuation, but IndicTrans2 was trained on punctuated sentences. On FLEURS dev, translating
the human transcript with its punctuation instead of without it gains **+2.93 chrF++** into English
(+2.05 … +3.85) and +2.43 into Hindi. On test the cost was 4.4 and 2.5, more than the whole edge build. This
follow-up asks two questions:

1. **Does restoring punctuation recover that cost?** And is a model needed for it, or does a full stop at the
   end do as well?
2. **Is it worth its place on the device?** That means the gain in the shipped pipeline (edge ASR into the
   int8 MT), memory under the same 1,536 MB ceiling, and an exact port to the Android app.

## What exists

- **ai4bharat/Cadence-Fast** (MIT, 268M parameters). It is Gemma-3-270M with bidirectional attention and a
  31-label token classifier. It is distilled from Cadence (Gemma-3-1B), covers English and all 22 scheduled
  languages including Telugu, and comes from the same group as IndicTrans2 and IndicConformer.
  - Of its 268M parameters, 168M are the 262,144-token embedding table. Telugu uses a small part of it.
- **The paper** ([2506.03793](https://arxiv.org/abs/2506.03793)) reports punctuation F1 only. For Telugu, the
  1B model scores 0.53–0.79 macro-F1 depending on the test set; Cadence-Fast is stated to reach about 94% of
  Cadence. Its effect on translation is listed as future work, so this follow-up measures something the paper
  does not.
- **No smaller Telugu model** was found on the Hugging Face Hub. The IndicBERT-based IndicPunct models it
  compares against cover fewer marks. The full Cadence (1B) is too large for the edge.
- **The reference behaviour is the `cadence-punctuation` package (1.1.0)**:
  1. argmax per token;
  2. the punctuation is appended after its token;
  3. script-based mark corrections, which leave Telugu unchanged;
  4. unbalanced quotes and brackets are removed, and spacing is cleaned up.

  The model code makes attention bidirectional by overriding a method that transformers stopped calling for
  Gemma 3 after the 4.5x masking rewrite. So the attention mode depends on the installed version. Rule U0
  settles it on FLEURS train text before any dev run.

## Systems compared

The punctuation options run on the Telugu text before translation:

| Option | What it does |
|---|---|
| `none` | nothing (the shipped pipeline, `translate-te-v1`) |
| `stop` | appends "." (131 of the 140 dev references end in ".") |
| `cadence` | Cadence-Fast as its package runs it, PyTorch fp32, attention mode from U0 |
| `cadence-edge` | the edge build: ONNX, Telugu-trimmed vocabulary, int8, same decoding in portable code |

Each option is applied to two inputs:

| Input | Translated by | Answers |
|---|---|---|
| gold-plain: the human transcript as a perfect ASR would write it | the reference MT (PyTorch, beam 5) | question 1, free of ASR errors |
| the edge ASR output (`runs/translation/dev/edge_dev.jsonl`) | the edge MT as shipped (int8; en greedy, hi beam 5) | question 2, the real pipeline |

`none` on both inputs, and gold-punct (the ceiling), already exist from the translation stage.

## Pre-registered rules

All rules are read on FLEURS dev. Deltas are paired chrF++, with 95% intervals from a sentence-clustered
bootstrap.

| Rule | Question | Accepted if |
|---|---|---|
| U0 | Which attention mode is the reference? | chosen on FLEURS train text: the higher word-level micro-F1 over . , ? (recorded, not a rule) |
| U1 | Does restoration recover part of the cost? | cadence − none ≥ **+1.0** te→en on gold-plain, lower bound > 0 |
| U2 | Does the model beat a full stop? | cadence − stop ≥ **+0.5** te→en on gold-plain, lower bound > 0 |
| U3 | Does it pay in the shipped pipeline? | cadence-edge − none ≥ **+1.0** te→en, lower bound > 0, and te→hi lower bound ≥ −0.5 |
| U4 | Does it beat a full stop in the pipeline? | cadence-edge − stop ≥ **+0.5** te→en, lower bound > 0 |
| U5 | Does the edge build punctuate like the reference? | the trim changes no label on any dev ASR output, and cadence-edge − cadence ≥ −0.5 te→en in the pipeline |
| U6 | Does the free full stop pay in the pipeline? | stop − none te→en lower bound > 0 |
| U7 | Does it fit? | desktop bench with punctuation loaded: peak memory ≤ 1,536 MB (T9's ceiling) |
| U8 | Is the Kotlin port exact? | golden vectors identical (tokenizer, labels, output text) |

**What ships:**
- **Cadence-Fast, on by default**, if U3, U4, U5 and U7 are accepted; U8 must also pass before the app uses
  it.
- **Cadence-Fast as an optional stage, off by default**, if U3 and U4 are accepted but U7 fails.
- **Otherwise the full stop** ships if U6 is accepted, **or nothing** if it is not.

U1 and U2 answer the science question on clean text. They do not gate shipping.

**Thresholds.** +1.0 is about a third of the +2.93 that human punctuation buys. +0.5 over the full stop is the
same margin rule T5 used for beam search. The quantisation margin (−0.5) is half of T4's: the stage is only
worth about +1.0, so a build that gives back more than half of that is no longer the model that was tested.

**FLEURS test is not used.** It has been decoded once, for `translate-te-v1`. A single decode for this
follow-up may be added only with the owner's approval and a dated amendment written before it runs.

## The edge build

- **Vocabulary trim.** Keep the tokens made only of Telugu-block characters and the space marker, plus the 256
  byte tokens and the special tokens. Byte-pair tokens are always substrings of their input, so on Telugu-only
  text (the edge ASR emits nothing else) the trimmed model sees the same ids and gives the same labels. U5 checks
  this on every dev ASR output. The trim removes most of the 168M embedding parameters.
- **Quantisation.** Dynamic int8 for the transformer's linear layers. If U5's quantisation criterion fails, the
  build is re-tested once with the embeddings and the classifier in fp32, then fp16, as T4 did for the MT.
- **Choices are made on train text.** The trim alphabet, the quantisation scheme and the ONNX export settings
  are chosen and checked on FLEURS train transcripts. Dev sees only the frozen build.
- **Android.** The Gemma tokenizer is BPE with byte fallback, which the Kotlin SentencePiece port does not yet
  support. Byte fallback has to be added, then checked by golden vectors (U8). The model runs on the onnxruntime
  already in the app.

## Procedure

1. A separate WSL environment (`~/punct-env`) holds the reference. The MT reference environment stays pinned to
   transformers 4.46.3.
2. U0: run both attention modes on FLEURS train text, and record the choice.
3. Write the `stop` and `cadence` outputs on dev gold-plain and on the dev edge ASR text, translate them, score
   them, and read U1, U2 and U6.
4. Build the edge model on train text: export, trim, quantise. Freeze and commit its hashes, then read U5, U3
   and U4.
5. Run the desktop bench with punctuation (U7). Then the Kotlin port (U8) and the app, if the model ships.

## Known limits before starting

- **FLEURS clips are single sentences.** A full stop is therefore a strong baseline here, and commas and
  sentence breaks inside a segment are rare. Live VAD segments can hold several sentences or part of one, so the
  dev result may understate what a model adds in live use.
- **Training-data overlap is unknown.** Cadence was trained on web text (Sangraha, IndicCorp v2, FineWeb-2)
  and IndicVoices. FLORES sentences are not known to be in it, but this cannot be ruled out.
- **Labels are on tokens, not words.** A mark can land after a sub-word token, inside a word. The reference
  keeps that behaviour, and so does the edge build.

## Results on dev text (2026-12-14)

The reference ran in WSL `~/punct-env`: torch 2.6.0, transformers 4.57.1, cadence-punctuation 1.1.0, Cadence-Fast
revision `8971c5011e4fba5dcfbcac52744587d7da605534`, fp32, one sentence at a time (`tools/punct_reference.py`).
Re-translating the unpunctuated input reproduced the translation stage's gold-plain outputs exactly (311/311 en,
265/265 hi), so every difference below comes from the punctuation alone.

### U0: the package runs the model with the wrong attention

On transformers 4.57.1 the package's plain mask path is causal. A probe changed the last word of a sentence and
the logits of the earlier tokens did not move (largest change 6e-6), and the output had a full stop after almost
every token. With an explicit bidirectional mask the earlier logits moved by up to 0.80, and the sentence came out
right. On 500 FLEURS train sentences:

| Attention | Micro-F1 (. , ?) | Full stop | Comma | Question mark |
|---|---|---|---|---|
| **bidirectional (chosen)** | **0.730** | 0.873 | 0.496 | 0.800 |
| causal (the package as installed today) | 0.037 | 0.038 | 0.000 | 0.029 |

Anyone running `cadence-punctuation` with transformers 4.53 or later gets the causal result without any warning.

### U1 and U2: rejected

| FLEURS dev, gold-plain, reference MT | te→en chrF++ Δ (95% CI) | te→hi chrF++ Δ (95% CI) |
|---|---|---|
| Full stop − none | +0.16 (−0.53 … +0.95) | +0.60 (−0.29 … +1.47) |
| Cadence-Fast − none (**U1**: ≥ +1.0, lower bound > 0) | +0.60 (−0.23 … +1.45) | +1.17 (+0.29 … +2.12) |
| Cadence-Fast − full stop (**U2**: ≥ +0.5, lower bound > 0) | +0.43 (−0.26 … +1.17) | +0.57 (−0.10 … +1.27) |

On the dev reference transcripts, Cadence-Fast's punctuation scores micro-F1 0.773 (full stop 0.907, comma 0.567,
question mark 0; dev has almost no question marks). The full stop alone scores 0.639.

### Where the punctuation cost goes (exploratory, not pre-registered)

Two extra inputs, translated by the same reference MT and scored with the same paired bootstrap:
- *normalised*: the human transcript with every gold-plain normalisation except punctuation removal;
- *oracle*: the gold-plain words with the human . , ? put back after the words that carry them.

| Step | te→en | te→hi |
|---|---|---|
| Normalisation (Latin case, zero-width joiners, digits), punctuation kept | −0.36 (−0.72 … −0.06) | +0.05 (−0.08 … +0.20) |
| Removing the punctuation | −2.57 (−3.41 … −1.75) | −2.48 (−3.55 … −1.43) |
| Putting back the human . , ? (oracle) | +1.98 (+1.26 … +2.77) | +2.13 (+1.24 … +3.05) |
| Putting back Cadence-Fast's punctuation | +0.60 (−0.23 … +1.45) | +1.17 (+0.29 … +2.12) |
| Oracle − Cadence-Fast | +1.38 (+0.63 … +2.07) | +0.95 (+0.28 … +1.65) |

- **P1's gap is punctuation, not normalisation.** Normalisation explains 0.36 of the 2.93 into English.
- **Three marks recover most of it.** A full stop at the end is worth little (+0.16), because the MT already ends
  sentences well. The gain is in the commas and sentence breaks inside a sentence.
- **Cadence-Fast is not accurate enough there.** Its errors cost 1.4 chrF++ into English against the oracle.
  Into Hindi it recovers about half of what the oracle does.

## Version 2: a fine-tuned restorer

Pre-registered 2026-12-14, after U0–U2 and the decomposition above were read. Nothing below had been run:
- no fine-tuning beyond a 20-step smoke test on FLEURS train text;
- no IN22 sentence punctuated or translated;
- no punctuation applied to the dev ASR output.

**Why.** The human . , ? are worth about +2.0 chrF++ in both directions, and Cadence-Fast gets a third (en) to a
half (hi) of that. The gap is in commas and sentence breaks, which training on text like FLEURS should improve.
In the smoke test, 20 steps on FLEURS train text moved held-out F1 from 0.73 to 0.79. That is train-only, but
the model clearly learns from this kind of text.

**What changes from version 1.**
- U3, U4, U5, U7 and U8 are **withdrawn unread**: the base model's edge build is not made. Their text stays in
  the config.
- U0, U1, U2 and U6 stand unchanged. U6 (the full stop in the pipeline) is still read and still decides if
  nothing else ships.

**Data.** IN22 and BPCC are gated on the Hugging Face Hub. Their text stays on D: and is not committed.

| Role | Data |
|---|---|
| Training | Telugu side of BPCC-Human: wiki, daily, ILCI, bpcc-seed-latest (not MASSIVE, whose utterances carry no punctuation). Plus FLEURS te train. |
| Kept out of training | Every sentence whose plain form matches one in FLEURS te dev or test, IN22-Gen or IN22-Conv |
| Checkpoint selection | 2% of the training text (500–2,000 sentences), held out |
| Fresh evaluation (V1–V3) | IN22-Gen (1,024) + IN22-Conv (1,503): Telugu source, English and Hindi references. Never used by this project before. |
| Pipeline (V4–V6) | FLEURS dev edge ASR, edge MT as shipped, as in version 1 |

**Recipe** (fixed in `tools/punct_train.py`, `RECIPE`):
- Input and labels: the plain words; each word's first . , ? goes on its last token, and every other token is
  O.
- Data handling: sentences with no mark are dropped. 30% of examples join the next 1–2 sentences, so breaks
  inside a segment are seen.
- Training: bidirectional attention; embeddings frozen; AdamW at 2e-5 with 5% warm-up and linear decay; 2
  epochs; batch 32; bf16 autocast.
- Selection: the checkpoint with the best held-out micro-F1, evaluated every 500 steps, is kept.

| Rule | Question | Accepted if |
|---|---|---|
| V0 | Which checkpoint? | best held-out micro-F1 (recorded, not a rule); IN22 punctuation F1 of the base and fine-tuned models reported |
| V1 | Does it recover the cost on fresh text? | IN22 te→en: cadence-ft − none ≥ **half of oracle − none**, lower bound > 0 |
| V2 | Did fine-tuning help? | IN22 te→en: cadence-ft − cadence lower bound > 0 |
| V3 | Does it beat a full stop? | IN22 te→en: cadence-ft − stop ≥ **+0.5**, lower bound > 0 |
| V4 | Does it pay in the pipeline? | U3's thresholds, with cadence-ft-edge |
| V5 | Does it beat a full stop in the pipeline? | U4's thresholds, with cadence-ft-edge |
| V6 | Is the edge build faithful? | U5's thresholds and fallbacks, against cadence-ft |
| V7 | Does it fit? | U7's ceiling (1,536 MB), with cadence-ft-edge |
| V8 | Is the Kotlin port exact? | U8's test |

V1 is relative because IN22's punctuation cost is unknown until it is read. On dev, the base model recovered
30% (en) and 55% (hi) of the oracle's gain.

**Order.**
1. The checkpoint is frozen (hash committed) before V1–V3 are computed.
2. **If V1 is rejected,** the edge build and V4–V8 are skipped, and U6 decides alone.
3. Otherwise the edge build is made on FLEURS train text and frozen before V4–V6 are computed.

**What ships:**
- **cadence-ft-edge, on by default,** if V1, V4, V5, V6 and V7 are accepted (V8 before the app uses it).
- **cadence-ft-edge as an optional stage, off by default,** if V1, V4 and V5 are accepted but V7 fails.
- **Otherwise the full stop** if U6 is accepted, or nothing.

**Known limits.**
- **Dev has been read.** The pipeline rules (V4–V6) use FLEURS dev, whose text-level results (U1, U2, the
  decomposition) led to this version. Only the ASR side of dev is unread. V1 on IN22 is the fresh check and gates
  shipping for that reason.
- **IN22 is text, not speech.** V1–V3 measure punctuation on perfect transcripts. Only V4–V6 include ASR errors.
- **Training-text overlap.** IndicTrans2 was trained on BPCC, so the MT has seen the restorer's training
  sentences. This does not touch the evaluation, which uses IN22. Cadence's web training data could hold IN22
  text; this cannot be ruled out.

## Version 2 results (2026-12-14)

**Nothing ships.** The pipeline stays `translate-te-v1`, which translates the ASR output with no punctuation stage.
- **On fresh text the fine-tuned restorer passes** (V1, V3). Into English it recovers 57% of what the human
  . , ? recover.
- **In the shipped pipeline it falls short** (V4). The gain over no punctuation is +0.76 chrF++ into English;
  the bar was +1.0 with a lower bound above 0.
- **The full stop alone does nothing in the pipeline** (U6).

| Rule | Verdict | The number it turned on |
|---|---|---|
| V0 | reported | held-out F1 0.786 → **0.893** at step 6,000; IN22 punctuation F1 0.722 → 0.786 |
| V1 | **accepted** | IN22 te→en: cadence-ft − none +1.24 (+0.97 … +1.51) ≥ half of oracle − none (+1.10) |
| V2 | rejected | IN22 te→en: cadence-ft − Cadence-Fast +0.10 (−0.10 … +0.30) |
| V3 | **accepted** | IN22 te→en: cadence-ft − full stop +0.82 (+0.60 … +1.04) |
| V4 | rejected | dev pipeline te→en: cadence-ft-edge − none +0.76 (−0.05 … +1.53); needed ≥ +1.0 and lower bound > 0 |
| V5 | **accepted** | dev pipeline te→en: cadence-ft-edge − full stop +0.86 (+0.09 … +1.62) |
| V6 | **accepted** | trim changes no label (311/311); int8 − fp32 cadence-ft +0.11 (−0.09 … +0.31) |
| V7, V8 | not run | no ship outcome depends on them once V4 is rejected (dated note in the config) |
| U6 | rejected | dev pipeline te→en: full stop − none −0.10 (−0.74 … +0.55) |

### Training and the freeze (V0)

**Data.**
- 177,847 training sentences:

  | Source | Sentences |
  |---|---|
  | BPCC wiki | 29,587 |
  | daily | 2,621 |
  | ILCI | 69,379 |
  | bpcc-seed | 76,950 |
  | FLEURS train | 1,310 |

- Held out: 2,000 sentences.
- No training sentence matched one of the 2,959 evaluation sentences (FLEURS dev and test, IN22) in plain form.

**The run.**
- 7,674 steps (2 epochs).
- 3.3 h of wall time on the RTX 4070. For two of those hours the card was shared with a translation job and both
  stalled. The stall slowed the run and changed nothing else: same steps, same data order.

**Held-out micro-F1:**

| Step | Held-out micro-F1 |
|---|---|
| 0 (base) | 0.786 |
| 2,000 | 0.875 |
| 4,500 | 0.889 |
| **6,000** | **0.893** |
| 6,500–7,674 | 0.891–0.892 |

Step 6,000 was kept and frozen in `configs/punctuation-cadence-ft.json` before any IN22 translation was scored.

| IN22 (2,527), word-level F1 | Micro (. , ?) | Full stop | Comma | Question mark |
|---|---|---|---|---|
| Full stop at the end | 0.545 | 0.866 | 0 | 0 |
| Cadence-Fast | 0.722 | 0.860 | 0.512 | 0.854 |
| **cadence-ft** | **0.786** | **0.917** | **0.627** | **0.884** |

### IN22 (V1–V3): fresh text, reference MT

The reference MT ran at batch size 8 for every system. At 16, one IN22-Conv line without punctuation made the 1B
model degenerate to 189 tokens and run out of the GPU's memory. This was fixed before any IN22 score existed. On
the batch that failed, batch size 8 gave the same output as batch size 1 for all 16 sentences.

| IN22-Gen + IN22-Conv (2,527), reference MT | te→en Δ (95% CI) | te→hi Δ (95% CI) |
|---|---|---|
| Human punctuation − none (gold-punct) | +3.41 (+3.08 … +3.76) | +2.87 (+2.52 … +3.26) |
| Oracle (human . , ? only) − none | +2.19 (+1.92 … +2.47) | +2.16 (+1.86 … +2.50) |
| Full stop − none | +0.43 (+0.23 … +0.62) | +0.71 (+0.46 … +0.97) |
| Cadence-Fast − none | +1.14 (+0.88 … +1.43) | +1.40 (+1.06 … +1.76) |
| **cadence-ft − none (V1)** | **+1.24 (+0.97 … +1.51)** | +1.56 (+1.25 … +1.92) |
| cadence-ft − Cadence-Fast (V2) | +0.10 (−0.10 … +0.30) | +0.17 (−0.01 … +0.34) |
| cadence-ft − full stop (V3) | +0.82 (+0.60 … +1.04) | +0.85 (+0.63 … +1.11) |
| Oracle − cadence-ft | +0.95 (+0.74 … +1.17) | +0.60 (+0.42 … +0.77) |

- **IN22 is easier than FLEURS dev for any restorer.** On IN22 the base model recovers 52% (en) and 65% (hi) of
  the oracle's gain; on dev it recovered 30% and 55%. Read alone, the base model would also clear V1's bar
  (+1.14 ≥ +1.10).
- **Fine-tuning improved the punctuation more than the translation.** Comma F1 rose from 0.51 to 0.63, but on
  clean text the MT gain over the base model is +0.10 into English, within noise (V2).
- **About 1.2 of the 3.4 points the human source is worth come from outside the three marks.** That is the
  difference between gold-punct and the oracle: other marks, and the source's own spelling and casing. A
  . , ? restorer cannot recover it.

### The edge build (V6)

**How it was built.** The same procedure as the base model's feasibility build ([section 5](#the-edge-build)),
applied to the frozen checkpoint:
- vocabulary trimmed to 2,037 of 262,144 tokens;
- ONNX opset 17;
- dynamic int8 (MatMul and Gemm, per channel): 108 MB, against 407 MB for fp32.

**Before freezing, on FLEURS train text** (343 all-Telugu sentences):
- trim, tokenizer, decoding and fp32 ONNX were identical on every sentence;
- int8 gave identical text on 91.5% of sentences, with 99.75% token-label agreement.

It was frozen in `configs/punctuation-cadence-ft-edge.json` before any of V4–V6 was computed.

**On the dev ASR output** (311 utterances):
- the trim was identical on all of them;
- int8 gave identical text on 93.9%, with 99.83% token-label agreement.

Quantisation costs nothing measurable in the pipeline: +0.11 into English, −0.30 into Hindi. int8 stays.

### The dev pipeline (V4, V5, U6): edge ASR, edge MT as shipped

| FLEURS dev, edge ASR → edge MT | te→en Δ (95% CI), n = 311 | te→hi Δ (95% CI), n = 265 |
|---|---|---|
| Full stop − none (U6) | −0.10 (−0.74 … +0.55) | −0.04 (−0.77 … +0.68) |
| Cadence-Fast − none | −0.19 (−1.12 … +0.70) | +0.69 (−0.00 … +1.39) |
| **cadence-ft-edge − none (V4)** | **+0.76 (−0.05 … +1.53)** | +0.84 (−0.03 … +1.70) |
| cadence-ft-edge − full stop (V5) | +0.86 (+0.09 … +1.62) | +0.88 (+0.43 … +1.35) |
| cadence-ft-edge − cadence-ft fp32 (V6) | +0.11 (−0.09 … +0.31) | −0.30 (−0.82 … +0.03) |

V4's Hindi condition passed (lower bound −0.03 ≥ −0.5). Its two English conditions failed.

### What ships

The version 2 ship logic:
- The restorer ships, on by default or as an optional stage, only if V4 passes. V4 failed.
- The full stop ships only if U6 passes. U6 failed.

So **nothing ships.** The edge build, its runtime (`src/telugu_asr/edge/punct.py`) and the fine-tuned checkpoint
stay in the repository and on D:. They are not part of the bundle, and the Android app does not use them.

### Exploratory (read after the rules; not pre-registered)

| | te→en Δ (95% CI) | te→hi Δ (95% CI) |
|---|---|---|
| Dev pipeline: cadence-ft − Cadence-Fast (both PyTorch fp32) | +0.84 (+0.29 … +1.42) | +0.46 (−0.01 … +0.91) |
| IN22-Gen (1,024): cadence-ft − none, oracle − none | +1.13, +1.93 | +1.59, +2.03 |
| IN22-Conv (1,503): cadence-ft − none, oracle − none | +1.43, +2.70 | +1.53, +2.42 |
| IN22-Conv: cadence-ft − Cadence-Fast | +0.23 (−0.03 … +0.50) | +0.37 (+0.16 … +0.58) |

- **Fine-tuning helped most on ASR output.** In the dev pipeline cadence-ft beats the base model by +0.84 into
  English. That turns the base model's −0.19 into +0.65 (fp32) or +0.76 (int8). On clean text the gap is
  +0.10.
- **The pipeline bar was the binding one.** With 140 dev sentences the 95% interval is about ±0.8 chrF++, so a
  true gain of about +0.8 cannot clear "≥ +1.0, lower bound > 0" on dev. The bar was U3's, set before any result.
  It cannot be re-read on dev.
- **IN22-Conv behaves like IN22-Gen.** The conversational set loses more without punctuation (oracle +2.70) and
  gains slightly more from the restorer.

**What would change the outcome.** A pipeline test on speech the project has not read. FLEURS test is the only
such set with references here. Its one decode is reserved and needs the owner's approval plus a dated amendment
written before it runs.