# Telugu-ASR

[![ci](https://github.com/Yassharth/Telugu-ASR/actions/workflows/ci.yml/badge.svg)](https://github.com/Yassharth/Telugu-ASR/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![typed](https://img.shields.io/badge/typing-mypy%20strict-informational)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Offline, edge-deployable **Telugu speech → English / Hindi text** with **dialect identification**
and a **per-dialect fairness audit**. M.Tech project (Woxsen University), codename *Edge-ASR-Telugu*.

```
audio ─► VAD ─► IndicConformer (CTC | RNNT) ─► normalize ─► protect + glossary ─► IndicTrans2-Dist ─► restore ─► JSON
   └──────────────────────────► DialectHead (D1–D4) ─────────────────────────────────────────────────────┘
```

## Project requirements
1. Offline on resource-constrained devices
2. Telugu audio in noisy environments
3. Translated text output
4. Code-switching
5. All Telugu dialects, no loss
6. Extensible domain dictionaries

How each is addressed, and what is still unmeasured: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#1-requirements--design-response).

## Results

**[Full report](docs/REPORT.md)** (2026-12-04): fine-tuning on RESPIN, a Hindi replication, and CTC-only int8 edge
models. WER (%) on the RESPIN test slice:

| | Telugu | Hindi |
|---|---|---|
| Off-the-shelf IndicConformer (as published) | 27.34 | 10.05 |
| Best fine-tuned IndicConformer | 24.12 | 10.73 |
| **Edge model** (CTC only, int8, 186 MB, ~50× real time on a desktop CPU) | **25.91** | **11.39** |

- **Telugu:** the edge model beats the published model by 1.4 points and trails the best fine-tuned model by 1.8.
- **Hindi:** no fine-tune beat the published model, so the Hindi edge model is its own CTC head, 1.3 points
  behind its RNNT decoder.

**[Speech translation on the edge](docs/TRANSLATION.md)** (2026-12-13): Telugu speech → English and Hindi text.
It runs offline on CPU: VAD, the CTC edge model, then IndicTrans2-Dist in int8. Scored on FLEURS test against human
references, decoded once after a pre-registered freeze. chrF++:

| | → English | → Hindi |
|---|---|---|
| Full-size cascade (RNNT + IndicTrans2-Dist fp32, beam 5) | 56.8 | 42.5 |
| **Edge pipeline** (759 MB; ~13× real time on 4 desktop threads with both directions) | **55.6** | **41.8** |
| MT alone, on the human transcript with punctuation (ceiling) | 64.1 | 47.3 |

The edge pipeline is within the pre-registered 2-point margin of the full-size cascade. Missing punctuation costs
more (4.4 points into English) than the whole edge build. The Kotlin port matches the Python code on every golden
vector. Phone and Raspberry Pi measurements are pending.

## Status

| Component | State |
|---|---|
| Pipeline orchestration, audio I/O, VAD, augmentation | Implemented, unit-tested |
| IndicConformer wrappers (HF 600M, NeMo Telugu) | Implemented, **not run in CI** (gated weights) |
| IndicTrans2 wrapper + structural-token / glossary protection | Implemented; sentinel survival through IT2 **unmeasured** (E2 measures it) |
| Agglutination text layer: aksharas, nasal canonicalisation, glossary suffix modes + stem variants | Implemented, unit-tested; defaults unchanged until pre-registered experiments pass |
| MT experiment tooling E1–E8: tokenizer diagnostics, probes, chrF++ with CIs, vocab trimming, shallow-decoder student, LoRA/full training with SentencePiece sampling, CPU bench, pre-registration check | Implemented; tested on fakes and tiny models; **not yet run on IndicTrans2 weights** |
| Dialect-ID head + trainer | Implemented; **not trained** |
| Evaluation harness (WER, CER, CER-no-space, PS-WER v0, per-dialect CIs, paired tests) | Implemented, unit-tested |
| RESPIN adapter + audit | Reads the native `meta_*.json` release and Kaldi dirs; run on the Telugu release, zero-shot baseline: RNNT 27.27 / CTC 28.34 WER on test ([results](docs/RESULTS.md), [setup](docs/SETUP.md#4-connect-the-respin-folder-on-your-computer)) |
| ASR fine-tuning ablation: IndicConformer and Whisper-small, Telugu and Hindi, 65 pre-registered rules | Done: [report](docs/REPORT.md), [all results](docs/ABLATION_RESULTS.md) |
| CTC-only edge export (ONNX, dynamic int8, onnxruntime / sherpa-onnx) | Done for Telugu and Hindi; int8 costs ≤ 0.5 WER ([EDGE.md](docs/EDGE.md)); private Hugging Face repos until the RESPIN licence is confirmed |
| Dashboard: results, and transcription of uploaded audio with the edge models | `streamlit run app/ablation_dashboard.py` |
| INT8 sensitivity scan, stratified calibration | Implemented; not run on Telugu |
| Edge speech translation (VAD → CTC → IndicTrans2-Dist int8, te→en + te→hi) | Done on desktop, rules T1–T7 + T1k decided ([TRANSLATION.md](docs/TRANSLATION.md)); bundle `models/edge/translate-te`, runner for Raspberry Pi |
| Android demo app (`android/`) | Kotlin port tested on the JVM (golden vectors); release APK builds (46 MB, arm64-v8a), **not yet run on a phone** |
| ASR distillation | Not started (MT student tooling exists: E5) |

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate         # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]" && pytest                         # code-only, no model downloads
pip install -e ".[models]" && hf auth login               # then:
telugu-asr translate clip.wav --target en --decoder ctc
```
Windows and GPU specifics (onnxruntime-gpu vs CUDA version, C compiler for IndicTransToolkit, bash
scripts): [SETUP.md §6](docs/SETUP.md#6-windows-and-gpu-notes).
Research pilot (zero-shot, per-dialect, CTC vs RNNT): `scripts/run_baseline.sh`.
MT agglutination experiments (E1–E8, criteria pre-registered in `configs/mt_experiments.yaml`):
`scripts/run_mt_experiments.sh e1 e6 e2 base e8` then `telugu-asr prereg` ([setup](docs/SETUP.md#5-mt-agglutination-experiments-e1e8)).

## Docs
- [REPORT.md](docs/REPORT.md) – **full report**: fine-tuning ablation, Hindi replication and edge models
- [TRANSLATION.md](docs/TRANSLATION.md) – edge speech translation: pre-registered rules, the portable MT build, FLEURS results, devices, the Android app
- [PUNCTUATION.md](docs/PUNCTUATION.md) – punctuation restoration before translation (Cadence-Fast vs a full stop): pre-registered rules, the edge build plan
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) – pipeline, contracts, evaluation design, known gaps
- [DECISIONS.md](docs/DECISIONS.md) – why each component was chosen and what would reverse it
- [ROADMAP.md](docs/ROADMAP.md) – phases and exit criteria
- [RESULTS.md](docs/RESULTS.md) – measured zero-shot WER: overall, per dialect, noise, gender, domain
- [ABLATION.md](docs/ABLATION.md) – fine-tuning data-ladder ablation, pre-registered rules, supervisor dashboard (`streamlit run app/ablation_dashboard.py`); results: [ABLATION_RESULTS.md](docs/ABLATION_RESULTS.md) (every rule and contrast)
- [EDGE.md](docs/EDGE.md) – CTC-only edge models: the RNNT branch removed, ONNX int8 for onnxruntime / sherpa-onnx, and how the shipped arm is chosen
- [EVIDENCE.md](docs/EVIDENCE.md) – numbers used and their sources
- [GRAPHS.md](docs/GRAPHS.md) – code graph and traced model graph (regenerate: `python tools/build_graphs.py`; interactive: `docs/graphs/index.html`); Tree-sitter class/call graph, UML and sequence diagrams, GraphML and Cypher exports (`python tools/codegraph_ts.py` → `docs/graphs/ts/`)
- [glossary.md](docs/glossary.md) · [SETUP.md](docs/SETUP.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) – dev setup, checks (ruff, mypy, pytest, pre-commit), conventions · [CHANGELOG.md](CHANGELOG.md)

## Models and data (licences to respect)
| Asset | Licence / access |
|---|---|
| `ai4bharat/indic-conformer-600m-multilingual` | MIT, HF-gated |
| `ai4bharat/indictrans2-indic-en-dist-200M`, `indic-indic-dist-320M` (teacher `indic-en-1B`) | MIT, HF-gated (accept terms) |
| RESPIN-S1.0 (IISc SPIRE) | Licence **unconfirmed**; do not redistribute derived weights until checked |

No audio, transcripts or checkpoints are committed (`.gitignore`).

## Licence
Code: [MIT](LICENSE). The licence covers this repository's code only, not the models or datasets
above, which keep their own terms.

## Citation
See [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).
