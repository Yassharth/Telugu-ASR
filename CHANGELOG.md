# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- The punctuation follow-up, pre-registered (2026-12-14) before any punctuation was restored:
  `configs/punctuation.yaml` and `docs/PUNCTUATION.md`. It compares ai4bharat/Cadence-Fast and a plain full
  stop, on gold transcripts and in the shipped pipeline (rules U0–U8). Choices are made on FLEURS train text,
  rules are read on dev, and test is not used.
  - **U0:** the package runs the model causally on transformers ≥ 4.53, because its `_update_causal_mask`
    override is no longer called. Micro-F1 is 0.037 causal and 0.730 with an explicit bidirectional mask
    (`tools/punct_reference.py`).
  - **U1 and U2 rejected** on dev text. Cadence-Fast − none is +0.60 te→en (−0.23 … +1.45) and +1.17 te→hi;
    Cadence-Fast − full stop is +0.43 te→en.
  - Exploratory: the human . , ? alone recover +1.98 te→en and +2.13 te→hi.
- Version 2 of the punctuation rules (2026-12-14), pre-registered before any fine-tuning run or IN22 read:
  - Withdrawn unread: U3–U5, U7 and U8.
  - New rules V0–V8 for Cadence-Fast fine-tuned on BPCC-Human and FLEURS train text (`tools/punct_train.py`).
  - V1–V3 are read on IN22, which is new to the project. V4–V8 repeat the pipeline rules with the fine-tuned
    model.
- Version 2 results (2026-12-14). **Nothing ships**, so the pipeline stays `translate-te-v1` with no punctuation
  stage.
  - The fine-tuned restorer is `cadence-ft`. It was trained on 177,847 sentences and kept at step 6,000, with
    held-out F1 0.893 against 0.786 for the base model. Its manifest is `configs/punctuation-cadence-ft.json`.
    The trimmed int8 ONNX build (108 MB) is in `configs/punctuation-cadence-ft-edge.json`. Both were frozen
    before the rules they feed were read.
  - **V1 and V3 accepted** on IN22, with the reference MT, te→en:
    - cadence-ft − none is +1.24 (+0.97 … +1.51), against the bar of half the oracle's +2.19;
    - cadence-ft − full stop is +0.82.
  - **V2 rejected.** cadence-ft − Cadence-Fast is +0.10 (−0.10 … +0.30), although punctuation F1 rose from
    0.722 to 0.786.
  - **V4 rejected** in the dev pipeline. cadence-ft-edge − none is +0.76 te→en (−0.05 … +1.53), against a bar
    of ≥ +1.0 with the lower bound above 0.
  - **V5 and V6 accepted:**
    - V5: +0.86 over the full stop;
    - V6: the trim changes no label, and int8 vs fp32 is +0.11.
  - **U6 rejected:** the full stop − none in the pipeline is −0.10.
  - V7 and V8 were not run, because no outcome depends on them.
  - `tools/punct_edge.py` and `src/telugu_asr/edge/punct.py` hold the edge build and its runtime. They are not
    part of the bundle.
- Edge speech translation on FLEURS test, decoded once after the freeze (2026-12-13).
  - **T7 accepted.** The edge pipeline scores 55.6 chrF++ te→en and 41.8 te→hi. The full-size cascade scores
    56.8 and 42.5, so the edge pipeline is −1.19 and −0.71 behind, within the 2.0 margin.
  - Missing punctuation is the largest loss (−4.4 te→en). Whisper-small translate scores 20.4.
  - RESPIN per-dialect consistency view: `mt_score.py consistency`.
  - Desktop bench, full dev set: RTF 0.079, p50 latency 0.71 s, peak RSS 1,480 MB.
  - `tools/bench_clips.py` puts the 311 dev clips inside the bundle for the Pi and the phone.
- Android: `android/`, a Gradle project with a wrapper and JDK 17.
  - `:core` is plain Kotlin/JVM: a port of the text processing, a SentencePiece BPE reader (protobuf, nmt_nfkc
    charsmap trie, merges), the beam search, and an ONNX Runtime translator.
  - **T1k accepted**: all 3,910 preprocessing/BPE golden vectors from `tools/golden_vectors.py` are identical, and
    so are all 1,152 postprocessing vectors. The JVM tests need no SDK.
  - The regexes use explicit code-point classes frozen from Python's `regex` module, so Android's ICU engine
    cannot change the results.
  - `:app` is the demo app: live translation with text-to-speech, the on-device golden self-test, dev eval, and
    the T8/T9 benchmark. VAD and ASR run on sherpa-onnx 2.0.4 (its build with ONNX Runtime linked in) and MT on
    onnxruntime-android 1.23.2. One shared ONNX Runtime was not possible; see the dated clarification in
    TRANSLATION.md.
  - The release APK builds: 46 MB, arm64-v8a, Android Lint 0 errors. It has not run on a phone yet.
- Dashboard, Translation tab, now in five parts:
  - **Results:** a forest plot of where the chrF++ goes, and RESPIN chrF++ per dialect.
  - **Examples:** a per-clip browser with audio, both transcripts, every system's translations and sentence
    chrF++.
  - **Devices & Android app:** T8/T9 status per device, the on-phone self-test and agreement with the desktop
    (filled in once the files arrive), Kotlin parity, the APK, and how to run it.
  - **Try it** and **Write-up** (TRANSLATION.md).
- Dashboard, elsewhere: the translation headline on the Overview, rule progress in the sidebar, and the
  translation pipeline's ASR marked in the Edge models tab.
- REPORT.md section 4.6, speech translation on the edge (summary item 9).
- Edge speech translation, built and frozen on dev (2026-12-13). Everything below is checked against the
  official reference.
  - **Text processing.** `src/telugu_asr/edge/textproc.py` is a portable IndicProcessor + tokenizer. It passes
    T1 (1,955/1,955 identical source ids) and T2 (100% identical final text).
  - **Export.** `tools/export_mt.py` exports to ONNX with cross-attention K/V precomputed and one decoder graph
    with a K/V cache. It passes T3 (greedy identical to PyTorch on every dev sentence). Dynamic int8 passes T4
    (−0.1 chrF++).
  - **Runtime.** `src/telugu_asr/edge/mt.py` decodes greedy or beam on ONNX Runtime. Its beam search reproduces
    transformers' beam on every dev sentence. `src/telugu_asr/edge/pipeline.py` chains VAD → sherpa-onnx CTC →
    both MT directions, with `translate`, `eval` and `bench` commands.
  - **Bundle.** `tools/build_bundle.py` builds the 759 MB bundle. `configs/translate-te.pipeline.json` is the
    frozen configuration: the zero-shot CTC head (T6), int8, te→en greedy (T5-en rejected), te→hi beam 5
    (T5-hi accepted) and VAD silence 1.0 s.
  - **Dashboard.** A Translation tab.
  - **Tools.** `tools/mt_reference.py` (the reference, run in WSL on transformers 4.46.3), `mt_parity.py`,
    `mt_score.py`, `translation_report.py`, `whisper_translate.py`, `nemo_decode.py` and `golden_vectors.py`.
    `tools/export_ctc.py` was re-run for the zero-shot Telugu head.
  - **Dev results.** The edge pipeline scores 60.3 chrF++ te→en and 44.5 te→hi. The full-size cascade scores 61.0
    and 44.6. Missing punctuation costs 2.9 and triggers P1.
- Speech translation on the edge, pre-registered (2026-12-13, before any translation ran): `docs/TRANSLATION.md`
  and `configs/translation.yaml`. Telugu speech → English (IndicTrans2-Dist 200M) and Hindi (Indic-Indic-Dist
  320M) on an Android phone and a Raspberry Pi, scored against FLEURS human references. Rules T1–T9 cover
  exactness of the portable build, int8, beam vs greedy, which ASR feeds translation, edge vs full-size quality,
  real-time factor and memory, plus a punctuation trigger (P1).
- `docs/REPORT.md` (2026-12-04): the full report. It covers the questions, data, method and results (Telugu
  ladder, learning rate, seeds, Hindi replication, edge models), with a discussion, limitations, how to
  reproduce, and next steps. Four figures in `docs/figures/`, drawn by `tools/report_figures.py` from the
  study's own outputs (needs matplotlib). The README now leads with the edge results and links the report.
- Dashboard: a **Report** tab, after Overview. It renders `docs/REPORT.md` live from the repo, with its figures,
  working in-page links, links to the other docs on GitHub, and a download button.
- ASR fine-tuning ablation (`telugu-asr ablation ...`, `configs/ablation.yaml`, `docs/ABLATION.md`): 478-clip
  test slice, nested compute-matched 4/16/64 h + full rungs, a 4×-steps length arm, joint speaker bootstrap
  contrasts, a scaling-law prior and pre-registered rules. Track V (Whisper-small) runs locally; Track M
  (IndicConformer, NeMo) through `tools/nemo_finetune.py`.
- Streamlit supervisor dashboard: `app/ablation_dashboard.py`, with live GPU memory and utilisation.
- `docs/ABLATION_RESULTS.md`: Track V (Whisper-small) results. 4/16/64 h/full give 46.6/35.9/30.1/29.5 WER on the
  slice; V1–V3 pass. Track V now includes the full-pool arm (`run-v --arm full`), held out of the scaling fit.
- Ablation estimators:
  - `speaker_variance`: τ by a positive-part moment estimator with pooled (shrunk) within-speaker noise, reported
    with bootstrap intervals, the τ² truncation rate, empirical-Bayes shrinkage and a measured design effect.
  - The floor-pinning rate of the scaling fits.
  - The prior re-derived at the real 155.89 h pool (rule M5b).
  - Per-speaker slice seeding and sha256 slice hashes, checked by `slice`, `run-v` and `analyze`.
  - A dev slice (`slice --which dev`, `run-v --slice dev`).
  - Rules V4 (r64_long, data- or step-limited) and V5 (64 h → full on the dev slice).
- Track V results for V4 and V5. V4: step-limited, because 64 h at 10,000 steps beats 2,500 steps by 2.49 WER
  (test) and 1.79 (dev). V5: inconclusive, +0.16 (−0.45 … +0.72) on the dev slice. The ablation therefore
  no longer supports "64 h is enough data".
- Track V `full_long` arm (full pool at 10,000 steps) and rule V6. V6 passes: at 10,000 steps the full pool beats
  64 h by 2.54 WER on the dev slice (−3.17 … −1.89). Full-pool Whisper-small at 10,000 steps reaches 24.7 on the
  test slice and 22.3 on dev.
- Track M results: all nine IndicConformer-te arms, the 2,500-step grid plus the 10,000-step ladder, on the test
  and dev slices. The arms ran in WSL2 through `tools/run_nemo_queue.sh`.
  - The full pool at 2,500 steps is best: 24.1 WER on test and 23.0 on dev, against zero-shot 27.3 and 26.3.
  - M1, M2, M5, M5b and M7–M9 pass.
  - M3 reads DATA-LIMITED: four times the steps never help, and they hurt at 4 h and 16 h.
  - M4 fails: the prior predicted 5.1–5.8 points of gain by 64 h, and 2.2 were measured.
  - M6 is inconclusive.
- `tools/nemo_finetune.py --model-dir` and `NEMO_MODEL_DIR`, set in an untracked `tools/nemo_local.env`, keep
  trained `.nemo` files off the repo drive.
- Dashboard: auto-refresh every minute. An arm whose process died now shows as *interrupted* instead of
  *running*.
- Track M follow-ups, pre-registered 2026-12-02 as rules M10–M17:
  - a learning-rate sweep at 4 h and 16 h (lr 3e-5 and 1e-5, each at S and 4×S);
  - seeds 14 and 15 of 64 h and full.

  Per-arm lr and seed overrides come from `ARM_HPARAMS`. Sweep and seed arms stay out of the scaling fits.
- Hindi replication, pre-registered 2026-12-02 before any Hindi arm ran:
  - `configs/ablation_hi.yaml` holds rules HV1–HV7 and HM1–HM13. Each names the Telugu result it replicates and
    the verdict that result predicts, and the analysis reports whether each prediction held.
  - `configs/data_hi.yaml` holds the Hindi data preparation.
  - The ablation config now sets the output `root` and `language`, and the prior is optional.
  - The WSL wrapper picks the checkpoint from the job's language, and `NEMO_ROOT` selects the ablation.
  - The runner refuses a checkpoint whose language differs from the job's.
  - The dashboard has a Telugu/Hindi switch.
  - Scoring folds Devanagari digits to ASCII.
- Hindi IndicConformer ladder at lr 1e-5, pre-registered 2026-12-02 as rules HM14–HM27. Written after eight of
  the nine lr 1e-4 arms scored worse than zero-shot, and before any 1e-5 arm trained.
- `ablation nemo-plan --arms …` writes job files for the named arms only.
- CTC-only edge models (`docs/EDGE.md`):
  - `tools/export_ctc.py` cuts the hybrid's multisoftmax CTC head down to one language. It writes an
    upstream-NeMo CTC `.nemo`, an ONNX model with sherpa-onnx metadata, `tokens.txt` and the feature recipe, and
    checks that the log-probs match the hybrid's CTC branch.
  - `tools/ctc_onnx.py` quantises the model to int8 and runs it with onnxruntime (NeMo-identical numpy features)
    or sherpa-onnx.
  - `tools/edge_eval.py` picks the arm by the rule fixed before any CTC decode (lowest CTC dev WER) and scores
    the result.
  - `tools/nemo_finetune.py --decoder ctc` decodes an arm with its CTC head into `hyps*_ctc.jsonl`, beside the
    RNNT outputs.
- `tools/edge_eval.py compare`: puts the edge model next to the off-the-shelf model and the best fine-tuned model
  under one paired speaker bootstrap, and splits the gap into steps (fine-tuning, RNNT → CTC, ONNX export, int8,
  sherpa-onnx). The rows and differences were fixed in `docs/EDGE.md` before any CTC result was read.
- Dashboard: an **Edge models** tab. It shows the edge vs fine-tuned vs off-the-shelf comparison and transcribes an
  uploaded WAV, FLAC, OGG or MP3 file with any release in `models/edge/` (or `EDGE_MODELS_DIR`).
  `OrtCTC.long` transcribes long recordings in 30 s chunks.
- Edge releases, in private Hugging Face repos:
  - Telugu (16 h, lr 1e-5): 25.91 test WER, 1.43 better than the off-the-shelf model and 1.79 behind the best
    fine-tuned model.
  - Hindi (off-the-shelf CTC head): 11.39, 1.34 behind the off-the-shelf RNNT decoder.
  - At lr 1e-4, or at 10,000 steps, fine-tuning degraded the Telugu CTC head even where RNNT improved.
- `docs/ABLATION_RESULTS.md` (2026-12-03): the last follow-up runs and the edge models.
  - M10, M11: extra steps hurt at lr 3e-5 too (DATA-LIMITED at 4 h and 16 h).
  - M16, M17: the full pool beats 64 h on seeds 14 and 15 by the point estimate; M16 passes and M17 is
    inconclusive. Three seeds of the full arm span 0.84 points on dev, so the reported best run is the luckiest
    of three.
  - HM14–HM27: at lr 1e-5, IndicConformer-hi only ties zero-shot at 2,500 steps and is about 3 points worse at
    10,000. Fine-tuning on RESPIN never beats it.

### Corrected
- `docs/ABLATION_RESULTS.md` (2026-12-03): "a little data hurts" was the learning rate. At lr 1e-5, 4 h beats
  zero-shot (M15). The report now has the learning-rate follow-up (M12–M26) and the Hindi replication.
  - Every Whisper prediction replicates.
  - IndicConformer replicates up to 64 h, and every fine-tuned arm at lr 1e-4 is worse than zero-shot.
  - Zero-shot Whisper-small's 126% on Hindi is mostly loops. It writes Devanagari on 600 of 601 clips and scores
    54% without the loops, so it knows Hindi only weakly.
- `docs/ABLATION_RESULTS.md`: at 2,500 steps the 64 h rung sees its clips about once, not 0.6 times.
- `docs/ABLATION.md` and `docs/ABLATION_RESULTS.md` no longer suggest micro-batch 4 × 4 to save memory. The encoder
  uses BatchNorm, so 4 × 4 is not equivalent to 8 × 2.
- The ablation's ρ ≈ 0.03 holds for the zero-shot model only. Fine-tuned Whisper arms measure ρ ≈ 0.15–0.20.
- The prior's 64 h → full prediction is 1.6–1.8 points at 155.89 h, not 0.74 (which was for 98 h).
- `docs/ABLATION_RESULTS.md` no longer proposes decoding the sealed test clips; 64 h → full is inconclusive on
  the test slice.
- `docs/RESULTS.md`: zero-shot WER baseline on RESPIN and OpenSLR-66.
- MIT licence (`LICENSE`, `license = "MIT"` in `pyproject.toml`, `CITATION.cff`).
- `check-audio` command: decodes every file in a manifest and lists silent, unreadable, too-short
  or NaN audio, optionally writing a clean manifest. `prepare-respin` only checks that files exist,
  and RESPIN `train_te_noisy` contains clips that are pure digital silence (207 of 73,390).
- `py.typed` marker; the package is fully type-annotated and checked with strict mypy in CI.
- CI on Windows (Python 3.13) next to Ubuntu (3.11-3.13); build + `twine check` + installed-CLI
  smoke test; coverage report; Dependabot.
- pre-commit hooks (ruff, mypy, file hygiene), `.gitattributes` (LF everywhere), `.editorconfig`.
- `CONTRIBUTING.md`, `CITATION.cff`, pull-request template, Windows notes in `docs/SETUP.md`.

### Changed
- The `models` extra now installs `onnxruntime`, which the Hugging Face IndicConformer code imports.
- `probe` rejects an unknown `--suffix-modes` value before loading any model.
- `DialectPredictor` is a `typing.Protocol`.
- The package version is read from `telugu_asr.__version__`.

### Fixed
- `tools/export_ctc.py`: the parity check failed on clips whose transcript contains the unknown token. The
  hybrid's detokenizer writes it as `<unk>` and plain SentencePiece as ` ⁇ `, from the same token ids. The check
  now treats those two renderings as equal, and prints the clips that differ instead of the first three.
- `mt-bench` on Windows reports the process's peak working set; it previously reported the
  current RSS, which underestimates the peak.
- `tools/run_nemo_queue.sh` logged every failure as "exit 0", because `$(date)` overwrote `$?` before it was
  printed.

## [0.1.0]

First tagged state: cascade pipeline (VAD -> IndicConformer -> text layer -> IndicTrans2),
RESPIN adapter and audit, evaluation harness with per-dialect confidence intervals, MT experiment
tooling E1-E8, dialect-ID head and trainer, INT8 utilities, code and model graphs.
