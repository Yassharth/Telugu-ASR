# Punctuation for the edge translation pipeline

Started 2026-12-14 by trigger P1 of the translation stage ([TRANSLATION.md](TRANSLATION.md)). The rules are in
`configs/punctuation.yaml`, written before any punctuation was restored on any FLEURS split. Version 2 (same day)
withdraws the base model's edge build and pre-registers a fine-tuned model; see [section 9](#version-2-a-fine-tuned-restorer).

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

**What changes in version 1.**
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