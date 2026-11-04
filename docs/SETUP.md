# Setup

## 1. Code-only (laptop, CI)
```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.11+; Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu   # for dialect/quant tests
pip install sentencepiece protobuf transformers peft   # MT tooling tests (tiny models, no downloads)
pytest
```

## 2. Model inference
```bash
pip install -e ".[models]"
hf auth login                  # accept terms on the IndicConformer and IndicTrans2 model pages first
telugu-asr translate sample.wav --target en
```

## 3. Telugu-only IndicConformer + fine-tuning (NeMo fork)
AI4Bharat ships IndicConformer checkpoints for a fork of NeMo (branch `nemo-v2`, see
github.com/AI4Bharat/IndicConformerASR). Install it in a separate environment, download
`indicconformer_stt_te_hybrid_ctc_rnnt_large`, then set in `configs/pipeline.yaml`:
```yaml
asr:
  backend: nemo_telugu
  nemo_path: models/indicconformer_stt_te_hybrid_ctc_rnnt_large.nemo
```
Training needs a GPU (Colab / rented). The 32 GB laptop is fine for data prep and evaluation.

## 4. Connect the RESPIN folder on your computer
Everything runs on the machine that holds the data; nothing is uploaded. Clone this repo there.

**Expected layout** (standard RESPIN-S1.0 download, unpacked anywhere under one folder):
```
~/Desktop/RESPIN/
  IISc_RESPIN_train_te_small/
    meta_train_te_small.json        # utt_id -> {wav_path, text, dialect, lid, duration}
    <audio referenced by wav_path, relative to this folder>
  IISc_RESPIN_dev_te_.../meta_dev_te_....json
  IISc_RESPIN_test_te_.../meta_test_te_....json
```
Kaldi folders made by `respin_baselines/data_prep.py` (`wav.scp`, `text`, `utt2spk`, `utt2dialect`)
also work. Folder and file names only need to contain the split (`train`/`dev`/`test`) and `te`.

```bash
# 1. See what is found (no files written)
telugu-asr prepare-respin --root ~/Desktop/RESPIN --list
#    Windows: --root "C:/Users/<you>/Desktop/RESPIN"

# 2. Build manifests (checks every wav exists; problems go to data/manifests/*.problems.txt)
telugu-asr prepare-respin --root ~/Desktop/RESPIN

# 2b. Decode every file and drop silent / corrupt clips before training (step 2 only checks existence)
telugu-asr check-audio --manifest data/manifests/respin_te_train.jsonl \
  --out data/manifests/respin_te_train.bad.jsonl --write-clean data/manifests/respin_te_train.clean.jsonl

# 3. Audit: hours / speakers / dialects per split, train-test speaker and sentence overlap
telugu-asr audit --train data/manifests/respin_te_train.jsonl --eval data/manifests/respin_te_test.jsonl

# 4. CPU pilot: 25 test utterances per dialect, CTC head
telugu-asr decode --manifest data/manifests/respin_te_test.jsonl --out runs/pilot_ctc/hyps.jsonl --per-dialect 25
telugu-asr eval --manifest runs/pilot_ctc/manifest.jsonl --hypotheses runs/pilot_ctc/hyps.jsonl \
  --output-dir runs/pilot_ctc/report          # per-dialect WER/CER/PS-WER with CIs -> report.md
```
Set `respin.root` in `configs/data.yaml` to drop `--root`. If `wav.scp` holds absolute paths from
another machine (`/data/Database/RESPIN/...`), set `respin.wav_prefix_map`. Speaker IDs are the
first five `_`-separated fields of the utterance ID, as in RESPIN's own `data_prep.py`.

The pilot is 100 utterances (4 dialects × 25, at most 2 per speaker, so ≥ 52 speakers); its CIs are wide and it checks the setup works, it
is not a result. The full test set is 160 speakers: run `scripts/run_baseline.sh` for that.

## 5. MT agglutination experiments (E1–E8)
What each experiment tests and its pre-registered success criterion: `docs/ARCHITECTURE.md` §3.6 and
`configs/mt_experiments.yaml`. Read the criteria before running anything; do not edit a threshold
after results exist.

```bash
pip install -e ".[models,train]"   # train = peft (LoRA); a GPU is needed only for e3/e5 training
huggingface-cli login              # accept the terms on each ai4bharat/indictrans2-* page first:
                                   # indic-en-dist-200M (system), indic-en-1B (teacher), indic-indic-dist-320M (te->hi)
```

Check the tooling against the IndicTrans2 code you actually downloaded (tiny random model, no weights):
`python tools/check_it2_tooling.py --it2-code <snapshot dir with modeling_indictrans.py>` (add
`--compat-shims` for the older GitHub `huggingface_interface` code under transformers 5).

**Data** (under `data/mt/`, never committed). Test sets are JSONL rows `{"id", "src", "ref"}` plus
optional `"dialect"` and `"speaker"`; `telugu-asr mt-testset` converts line-aligned text files.

| File | How to make it |
|---|---|
| `flores_devtest_te_en.jsonl` | FLORES-200 devtest, Telugu and English sides as line files → `telugu-asr mt-testset --src tel.txt --ref eng.txt --group flores --out data/mt/flores_devtest_te_en.jsonl` |
| `in22_gen_te_en.jsonl`, `in22_conv_te_en.jsonl` | IN22-Gen / IN22-Conv (AI4Bharat), same conversion |
| `respin_test_asr_pairs.jsonl` | `telugu-asr decode --manifest data/manifests/respin_te_test.jsonl --out runs/asr_test/hyps.jsonl`, then teacher translations of the *gold* transcripts: `telugu-asr distill-data --input data/manifests/respin_te_test.jsonl --out data/mt/respin_test_teacher.jsonl`, then `telugu-asr asr-pairs --manifest data/manifests/respin_te_test.jsonl --hypotheses runs/asr_test/hyps.jsonl --translations data/mt/respin_test_teacher.jsonl --out data/mt/respin_test_asr_pairs.jsonl` |
| `respin_{train,dev}_asr_pairs.jsonl` | Same on train/dev (decode a dialect-balanced subset with `--per-dialect`; add `--include-clean` for gold-transcript pairs) |
| `bpcc_h_daily_te_en.jsonl` | BPCC-H-Daily Telugu–English (~8.5K human-translated conversational pairs) |
| `bpcc_general_te_en.jsonl` | A general-domain BPCC Telugu–English sample: the experience-replay pool |
| `te_corpus.txt` | Telugu sentences, one per line (e.g. the Telugu side of BPCC): vocabulary trimming and KD sources |

RESPIN has no English translations, so the ASR-input references are the 1.1B teacher's translations
of the gold transcripts (pseudo-references): E3/E8 measure robustness to ASR noise relative to the
teacher on clean text, not quality against human references.

**Run** (stages in order; each writes the files `configs/mt_experiments.yaml` reads):
```bash
scripts/run_mt_experiments.sh e1 e6 e2 base e8   # CPU: diagnostics, probes, baselines, canonicalisation
scripts/run_mt_experiments.sh e4                 # CPU: trim the source vocabulary, verify identical outputs
scripts/run_mt_experiments.sh e3                 # GPU: LoRA + SentencePiece sampling (and its alpha=0 control)
scripts/run_mt_experiments.sh e5                 # GPU for KD data + training; CPU benchmark
scripts/run_mt_experiments.sh prereg             # PASS / FAIL / MISSING per criterion -> runs/prereg.md
```
Teacher translations (`distill-data`, 1.1B model) are slow on CPU: generate them on a GPU (Colab) and
copy the JSONL back. The probe sets in `probes/` are drafts: have a native speaker from each region
review the tables in `tools/make_probes.py` (then rerun it) before quoting probe results.

## 6. Windows and GPU notes
Verified on Windows 11, Python 3.13, RTX 4070.

- **Venv.** `python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` (PowerShell) or
  `source .venv/Scripts/activate` (Git Bash). Without activating, call `.\.venv\Scripts\python`
  and `.\.venv\Scripts\telugu-asr` directly.
- **CUDA torch.** `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124`;
  check with `python -c "import torch; print(torch.cuda.is_available())"`.
- **ASR on the GPU.** The HF IndicConformer runs through onnxruntime and asks for the CUDA provider
  when torch sees a GPU. Install `onnxruntime-gpu` built for the *same CUDA major version* as torch:
  `onnxruntime-gpu==1.22.0` for CUDA 12. Newer onnxruntime-gpu wheels on PyPI target CUDA 13 and
  print `Failed to create CUDAExecutionProvider ... cublasLt64_13.dll ... missing` for every
  session, then keep running on the CPU (2.5-3x slower than the 4070 in our runs). Check with
  `python -c "import torch, onnxruntime as o; print(o.__version__, o.get_device())"`.
- **IndicTransToolkit** (MT) builds a C extension: install
  [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) ("Desktop
  development with C++") first, or `pip install -e ".[models]"` fails with
  `Microsoft Visual C++ 14.0 or greater is required`. ASR decoding and evaluation do not need it.
- **Hugging Face cache.** The warning about symlinks is harmless (files are copied instead); enable
  Developer Mode to save disk space, or set `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.
- **Shell scripts.** `scripts/*.sh` need Git Bash or WSL. The individual `telugu-asr` commands they
  call work in PowerShell unchanged; `.gitattributes` keeps the scripts LF so bash can run them.
- **Paths** with spaces work when quoted: `--root "D:/Data/RESPIN set"`.
- **Telugu in the console.** Set `PYTHONUTF8=1` if a redirected stdout shows `?` for Telugu.
