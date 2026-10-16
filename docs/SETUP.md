# Setup

## 1. Code-only (laptop, CI)
```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -e ".[dev]"
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu   # for dialect/quant tests
pytest
```

## 2. Model inference
```bash
pip install -e ".[models]"
huggingface-cli login          # accept terms on the IndicConformer and IndicTrans2 model pages first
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
