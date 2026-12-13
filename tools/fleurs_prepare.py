"""FLEURS Telugu for the translation stage (docs/TRANSLATION.md#evaluation-data).

Downloads the te_in dev/test TSVs and audio, and the en_us / hi_in TSVs (text only), then writes:

* ``<out>/fleurs_te_<split>.jsonl``      ASR manifest (NeMo keys + ``sentence_id``, ``gender``)
* ``<out>/fleurs_te_<split>_<tgt>.jsonl`` MT test set: ``id, src, src_plain, ref, cluster`` for tgt in en, hi.
  ``src`` is the transcript as written (gold-punct), ``src_plain`` the same normalised the way WER is scored
  (gold-plain). ``cluster`` is the FLORES sentence id: clips of one sentence share a reference, so the bootstrap
  resamples sentences. te->hi rows exist only for clips whose sentence has a hi_in text.
* ``<out>/parity_corpus.txt``             FLEURS te_in train + dev transcripts and the RESPIN Telugu dev-slice
  transcripts, de-duplicated (rules T1/T2; never FLEURS test).

Audio goes to ``--audio-root`` (default on D:), extracted from the tarballs with tarfile's ``data`` filter.

    python tools/fleurs_prepare.py --audio-root D:/Yash/data/fleurs --out data/translation
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from telugu_asr.text.normalize import normalize_for_scoring  # noqa: E402

FLEURS = "google/fleurs"
SR = 16000


def _download(path: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(FLEURS, path, repo_type="dataset"))


def read_tsv(lang: str, split: str) -> list[list[str]]:
    """FLEURS TSV rows: sentence id, file name, raw text, normalised text, characters, samples, gender."""
    csv.field_size_limit(1 << 30)
    with _download(f"data/{lang}/{split}.tsv").open(encoding="utf-8", newline="") as fh:
        return [r for r in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE) if r]


def texts_by_sentence(lang: str) -> dict[int, str]:
    """Raw text per FLORES sentence id over every split (the first one seen wins; they are identical)."""
    out: dict[int, str] = {}
    for split in ("train", "dev", "test"):
        for r in read_tsv(lang, split):
            out.setdefault(int(r[0]), r[2].strip())
    return out


def extract_audio(split: str, root: Path) -> Path:
    """Extract te_in/<split> audio into ``root/te_in/<split>``; skipped if the folder is already complete."""
    dest = root / "te_in" / split
    done = dest / ".complete"
    if done.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(_download(f"data/te_in/audio/{split}.tar.gz")) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".wav")]
        for m in members:
            m.name = Path(m.name).name  # flatten: the tarball nests the files in a split folder
        tf.extractall(dest, members=members, filter="data")
    done.write_text(f"{len(members)} files\n", encoding="utf-8")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-root", default="D:/Yash/data/fleurs")
    ap.add_argument("--out", default="data/translation")
    ap.add_argument("--respin-dev", default="data/ablation/slice_dev.jsonl", help="parity corpus addition")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    refs = {"en": texts_by_sentence("en_us"), "hi": texts_by_sentence("hi_in")}

    summary: dict[str, dict[str, int | float]] = {}
    for split in ("dev", "test"):
        audio_dir = extract_audio(split, Path(args.audio_root))
        rows = read_tsv("te_in", split)
        manifest, mt = [], {"en": [], "hi": []}
        for r in rows:
            sid, fname, raw = int(r[0]), r[1], r[2].strip()
            wav = audio_dir / fname
            if not wav.exists():
                raise FileNotFoundError(f"{wav} missing after extraction")
            uid = f"fleurs_te_{split}_{Path(fname).stem}"
            manifest.append(
                {
                    "id": uid,
                    "audio_filepath": str(wav),
                    "text": raw,
                    "duration": round(int(r[5]) / SR, 3),
                    "split": split,
                    "sentence_id": sid,
                    "gender": r[6],
                }
            )
            for tgt in ("en", "hi"):
                if sid in refs[tgt]:
                    mt[tgt].append(
                        {
                            "id": uid,
                            "src": raw,
                            "src_plain": normalize_for_scoring(raw),
                            "ref": refs[tgt][sid],
                            "cluster": f"s{sid}",
                        }
                    )
        for name, data in [(f"fleurs_te_{split}.jsonl", manifest)] + [
            (f"fleurs_te_{split}_{t}.jsonl", mt[t]) for t in ("en", "hi")
        ]:
            with (out / name).open("w", encoding="utf-8", newline="\n") as fh:
                for row in data:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[split] = {
            "clips": len(manifest),
            "sentences": len({m["sentence_id"] for m in manifest}),
            "hours": round(sum(m["duration"] for m in manifest) / 3600, 3),
            "en_refs": len(mt["en"]),
            "hi_refs": len(mt["hi"]),
        }

    corpus: dict[str, None] = {}
    for split in ("train", "dev"):
        for r in read_tsv("te_in", split):
            corpus.setdefault(r[2].strip(), None)
    respin = Path(args.respin_dev)
    if respin.exists():
        with respin.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    corpus.setdefault(json.loads(line)["text"].strip(), None)
    else:
        print(f"warning: {respin} not found; parity corpus is FLEURS only", file=sys.stderr)
    (out / "parity_corpus.txt").write_text("\n".join(t for t in corpus if t) + "\n", encoding="utf-8")
    summary["parity_corpus"] = {"sentences": sum(1 for t in corpus if t)}
    # Target-side texts (English, Hindi) of the train and dev splits, for checking the target paths of the
    # pre/postprocessing. Never test.
    for tgt, lang in (("en", "en_us"), ("hi", "hi_in")):
        texts: dict[str, None] = {}
        for split in ("train", "dev"):
            for r in read_tsv(lang, split):
                texts.setdefault(r[2].strip(), None)
        (out / f"parity_{tgt}.txt").write_text("\n".join(t for t in texts if t) + "\n", encoding="utf-8")
        summary["parity_corpus"][f"{tgt}_sentences"] = sum(1 for t in texts if t)
    (out / "fleurs_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
