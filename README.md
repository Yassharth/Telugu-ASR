# Telugu-ASR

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

## Status (v0.1.0)

| Component | State |
|---|---|
| Pipeline orchestration, audio I/O, VAD, augmentation | Implemented, unit-tested |
| IndicConformer wrappers (HF 600M, NeMo Telugu) | Implemented, **not run in CI** (gated weights) |
| IndicTrans2 wrapper + structural-token / glossary protection | Implemented; sentinel survival through IT2 **unmeasured** |
| Dialect-ID head + trainer | Implemented; **not trained** |
| Evaluation harness (WER, CER, CER-no-space, PS-WER v0, per-dialect CIs, paired tests) | Implemented, unit-tested |
| RESPIN adapter + audit | Reads the native `meta_*.json` release and Kaldi dirs; **not yet run on real Telugu data** ([setup](docs/SETUP.md#4-connect-the-respin-folder-on-your-computer)) |
| INT8 (dynamic), sensitivity scan, stratified calibration | Implemented; no Telugu numbers yet |
| Distillation, on-device export, app | Not started |

## Quickstart
```bash
pip install -e ".[dev]" && pytest                         # code-only, no model downloads
pip install -e ".[models]" && huggingface-cli login       # then:
telugu-asr translate clip.wav --target en --decoder ctc
```
Research pilot (zero-shot, per-dialect, CTC vs RNNT): `scripts/run_baseline.sh`.

## Docs
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) – pipeline, contracts, evaluation design, known gaps
- [DECISIONS.md](docs/DECISIONS.md) – why each component was chosen and what would reverse it
- [ROADMAP.md](docs/ROADMAP.md) – phases and exit criteria
- [EVIDENCE.md](docs/EVIDENCE.md) – numbers used and their sources
- [GRAPHS.md](docs/GRAPHS.md) – code graph and traced model graph (regenerate: `python tools/build_graphs.py`; interactive: `docs/graphs/index.html`)
- [glossary.md](docs/glossary.md) · [SETUP.md](docs/SETUP.md)

## Models and data (licences to respect)
| Asset | Licence / access |
|---|---|
| `ai4bharat/indic-conformer-600m-multilingual` | MIT, HF-gated |
| `ai4bharat/indictrans2-indic-en-dist-200M`, `indic-indic-dist-320M` | MIT |
| RESPIN-S1.0 (IISc SPIRE) | Licence **unconfirmed**; do not redistribute derived weights until checked |

No audio, transcripts or checkpoints are committed (`.gitignore`).
