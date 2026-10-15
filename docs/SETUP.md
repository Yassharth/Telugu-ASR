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

## 4. RESPIN
Place the Telugu release under `data/raw/respin_te/{train,dev,test}` as Kaldi directories
(`wav.scp`, `text`, `utt2spk`, optional `utt2dur`). If your copy is laid out differently, change
only `src/telugu_asr/data/respin.py::_read_kaldi_dir`. Then:
```bash
telugu-asr prepare-respin
telugu-asr audit --train data/manifests/respin_te_train.jsonl --eval data/manifests/respin_te_test.jsonl
```
Check `data/manifests/*.problems.txt`: every skipped utterance is listed there.
