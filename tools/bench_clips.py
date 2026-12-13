"""Put the benchmark clips (FLEURS Telugu dev, CC BY 4.0) inside the bundle, so the Pi and the phone run exactly
the clips the desktop bench ran (rules T8, T9; docs/TRANSLATION.md#devices-and-the-android-app).

    python tools/bench_clips.py      # -> models/edge/translate-te/bench/{<id>.wav, manifest.jsonl}

The clips are hard-linked, unchanged (float32 WAV, 16 kHz mono). The manifest names them ``BENCH/<id>.wav``; the
runner maps that prefix to wherever the bundle is, so the frozen runner needs no change:

    python runner/edge_translate.py bench --bundle . --manifest bench/manifest.jsonl --path-map BENCH=$PWD/bench ...

``bench/`` is not in pipeline.json's file list: it is test data, not part of the frozen pipeline.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data" / "translation" / "fleurs_te_dev.jsonl"
OUT = REPO / "models" / "edge" / "translate-te" / "bench"


def main() -> int:
    rows = [json.loads(x) for x in MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    out_rows, linked = [], 0
    for r in rows:
        src = Path(r["audio_filepath"])
        dst = OUT / f"{r['id']}.wav"
        if not dst.exists():
            try:
                os.link(src, dst)
                linked += 1
            except OSError:
                shutil.copy2(src, dst)
        out_rows.append({"id": r["id"], "audio_filepath": f"BENCH/{dst.name}", "duration": r["duration"]})
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8", newline="\n")
    total = sum(r["duration"] for r in out_rows)
    size = sum((OUT / f"{r['id']}.wav").stat().st_size for r in out_rows)
    print(f"{len(out_rows)} clips, {total / 60:.1f} min, {size / 1e6:.0f} MB ({linked} newly hard-linked) -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
