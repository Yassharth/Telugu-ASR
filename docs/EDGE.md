# CTC-only edge models

IndicConformer checkpoints are hybrids: one Conformer encoder (~115M parameters) feeds an RNNT decoder + joint and
an auxiliary CTC head. The ablation decodes with RNNT. For edge devices we ship the **CTC branch only**:

- No autoregressive decoder: one forward pass, then a frame-wise argmax.
- 14M fewer parameters (the RNNT decoder and joint, and the other 21 languages' CTC rows).
- It runs in any ONNX runtime, including [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) on Android, iOS,
  Raspberry Pi and desktop.

The CTC head was trained jointly with RNNT. The checkpoints use `aux_ctc.ctc_loss_weight: 0.3`, and every Track M
fine-tune kept that hybrid loss, so the head is fine-tuned too.

## How the head is cut down

The checkpoint's CTC head is a 512 → 5,633 convolution: 22 languages × 256 BPE tokens, plus blank. The AI4Bharat
NeMo fork keeps one language's 257 outputs at run time ("multisoftmax"). `tools/export_ctc.py` keeps exactly those
rows: the language's token block, which is contiguous, and blank, which goes last. The result is a standard NeMo
`EncDecCTCModelBPE` with the language's own SentencePiece tokenizer.

The export checks itself on dev clips. The CTC-only model's log-probs must equal the hybrid's CTC branch, and its
greedy transcripts must be identical. On the zero-shot Telugu checkpoint the log-prob difference was 0.0 on 8 of 8
clips, and all 8 transcripts were the same.

## Files in a release

| File | What |
|---|---|
| `model.int8.onnx` | encoder + CTC head, MatMul weights dynamically quantised to int8 (~186 MB). **The edge model.** |
| `model.onnx` | the same in float32 (~482 MB) |
| `tokens.txt` | sherpa-onnx token list, `piece id` per line, `<blk>` last |
| `features.npz` | the preprocessor's window and mel filterbank, for NeMo-identical features without NeMo |
| `model_ctc.nemo` | upstream NeMo `EncDecCTCModelBPE`; the fork is not needed to load it |
| `export.json` | provenance: source checkpoint, sha256s, parity check |
| `eval/` | WER of each runtime (`scores_{test,dev}.json`), CPU speed (`speed.jsonl`) and the comparison below (`compare_{test,dev}.json`) |
| `README.md` | the model card (in the Hugging Face repo) |

ONNX input: log-mel features `(B, 80, T)` (16 kHz, 25 ms Hann window, 10 ms hop, per-feature normalised) and
lengths `(B,)`. Output: log-probs `(B, T/4, 257)`. The metadata carries what sherpa-onnx's NeMo CTC loader reads:
`vocab_size`, `normalize_type` and `subsampling_factor`.

## Running it

sherpa-onnx (C++, Python, Kotlin, Swift and more) computes features itself:

```python
import sherpa_onnx, soundfile as sf
rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(model="model.int8.onnx", tokens="tokens.txt", num_threads=4)
audio, sr = sf.read("clip.wav", dtype="float32")        # 16 kHz mono
s = rec.create_stream(); s.accept_waveform(sr, audio); rec.decode_stream(s); print(s.result.text)
```

Plain onnxruntime + numpy, with NeMo's exact features: `python tools/ctc_onnx.py transcribe DIR clip.wav --int8`.
Recordings longer than 30 s are transcribed in 30 s chunks, because RESPIN training clips are shorter than that and
attention cost grows with the square of the length. A word that straddles a chunk edge can be split.
The edge dependencies (numpy, soundfile, onnx, onnxruntime, sherpa-onnx) live in their own venv, not the project's.

In the dashboard (`streamlit run app/ablation_dashboard.py`), the **Edge models** tab shows the comparison below
and transcribes an uploaded WAV, FLAC, OGG or MP3 file (any sample rate, mono or stereo) with any release in
`models/edge/`, or in `EDGE_MODELS_DIR` if that is set. It runs on the project venv's onnxruntime. Its int8
arithmetic can differ slightly from the version the releases were evaluated with: on 8 dev clips per language,
7 transcripts were identical.

## Building a release

```bash
# 1. CTC decode of every trained arm on the dev slice (GPU, NeMo env in WSL; never trains)
NEMO_ROOT=runs/ablation bash tools/run_nemo_wsl.sh <arm> --slice dev --decoder ctc       # -> hyps_dev_ctc.jsonl
# 2. choose the arm (project venv)
python tools/edge_eval.py select --config configs/ablation.yaml                           # -> runs/ablation/edge/selection.json
# 3. export (NeMo env; CPU is enough), quantise, decode, score
~/nemo-env/bin/python tools/export_ctc.py --nemo <arm model.nemo> --lang te --out DIR --check data/ablation/slice_dev.jsonl --path-map 'D:\=/mnt/d/'
python tools/ctc_onnx.py quantize DIR
python tools/ctc_onnx.py decode DIR --manifest data/ablation/slice_dev.jsonl --out DIR/eval/dev_ort_int8.jsonl --int8
python tools/edge_eval.py score --manifest data/ablation/slice_dev.jsonl DIR/eval/*.jsonl
```

## Which arm ships (fixed 2026-12-03, before any CTC dev decode)

Rule, per language: among the Track M arms with a CTC decode of the whole dev slice, zero-shot included, ship the
one with the **lowest pooled CTC WER on the dev slice**. A tie goes to fewer training steps. The test slice (478
Telugu / 601 Hindi clips) is decoded only for the chosen arm, after the choice, so the reported test WER is not
selected on. The sealed test clips (1,748 Telugu / 1,687 Hindi) are never decoded.

If zero-shot wins (plausible for Hindi, where every fine-tuned RNNT arm at lr 1e-4 lost to it), the release is
the CTC export of AI4Bharat's base checkpoint.

## How the edge model is compared (fixed 2026-12-03, before any CTC result was read)

The question a user has is what the edge model costs in accuracy. `tools/edge_eval.py compare` answers it per
language, on the test slice and on the dev slice, with one paired speaker bootstrap (stratified by dialect, the
analysis's 2,000 draws and seed). These are descriptive comparisons, not pre-registered rules.

Three models, with the edge release at the centre:

- **Off-the-shelf**: AI4Bharat's checkpoint as published, decoded with RNNT. Its own CTC head is decoded on both
  slices too, so the edge model can also be compared head-to-head with the same kind of decoder.
- **Best fine-tuned**: the fine-tuned arm (zero-shot excluded) with the lowest pooled RNNT dev WER; a tie goes to
  fewer steps. It is the best full-size model the ablation produced.
- **Edge release**: the shipped arm's CTC head, ONNX int8, run by sherpa-onnx.

Headline differences, each with its 95% interval:

1. edge release − off-the-shelf (RNNT)
2. edge release − best fine-tuned (RNNT)
3. best fine-tuned − off-the-shelf (RNNT), for scale
4. edge release − off-the-shelf CTC head

And the gap from off-the-shelf to the release, split into steps along the shipped arm: fine-tuning; RNNT decoder →
CTC head; NeMo → ONNX export; fp32 → int8; onnxruntime → sherpa-onnx. Size and CPU speed are reported beside WER,
because they are what the edge model buys.

## Results (2026-12-03)

Full tables, intervals and figures: [REPORT.md](REPORT.md#45-edge-models-ctc-only-int8).

| Test-slice WER (%) | Telugu | Hindi |
|---|---|---|
| Shipped arm | 16 h, lr 1e-5, 2,500 steps | off-the-shelf |
| Off-the-shelf, RNNT (as published) | 27.34 | 10.05 |
| Best fine-tuned, RNNT | 24.12 | 10.73 |
| **Edge release** (int8, sherpa-onnx) | **25.91** | **11.39** |
| Edge − off-the-shelf | −1.43 (−2.61 … −0.24) | +1.34 (+0.79 … +1.92) |
| Edge − best fine-tuned | +1.79 (+0.54 … +3.02) | +0.66 (−0.17 … +1.47) |

- **The RNNT → CTC switch costs about 1 point** in both languages.
- **Export, int8 and sherpa-onnx together cost 0.5 or less.**
- **Choosing by the CTC head mattered.** On Telugu, fine-tuning at lr 1e-4 or for 10,000 steps left the CTC head
  worse than the off-the-shelf model's, even where RNNT improved.

## Trial (zero-shot Telugu, 2026-12-02)

Its files were deleted on 2026-12-04; the shipped Telugu release replaces it. The first 150 dev-slice clips, which come from the first dev speakers only, so these numbers are indicative. The
desktop CPU ran 4 threads.

| Model | WER | real-time factor |
|---|---|---|
| CTC-only, onnxruntime fp32 | 21.97 | 0.026 |
| CTC-only, onnxruntime int8 | 22.55 | 0.018 |
| CTC-only, sherpa-onnx int8 | 22.80 | 0.019 |
| hybrid, RNNT (the ablation's zero-shot arm) | 22.80 | — |

int8 costs about 0.6 WER points here. sherpa-onnx computes its own features, which costs about 0.25 more.

## Licences

- IndicConformer checkpoints: MIT (AI4Bharat), gated on Hugging Face.
- RESPIN-S1.0: listed as CC BY 4.0 on the Government of India's AIKosh portal. The dataset's own terms-of-use PDF
  was unreachable (404) on 2026-12-03. Fine-tuned weights are therefore published to a **private** Hugging Face
  repository until the terms are confirmed. A zero-shot export involves no RESPIN training and is MIT.
