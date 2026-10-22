"""Check the MT tooling against IndicTrans2's own model code (tiny random config, no weights).

    python tools/check_it2_tooling.py --it2-code ~/.cache/huggingface/hub/models--ai4bharat--\
indictrans2-indic-en-dist-200M/snapshots/<rev>
    python tools/check_it2_tooling.py --it2-code IndicTrans2/huggingface_interface --compat-shims

The directory must hold ``modeling_indictrans.py`` and ``configuration_indictrans.py`` (any
IndicTrans2 snapshot or the GitHub ``huggingface_interface`` folder). Checks, each PASS/FAIL:

1. vocabulary trimming (E4) leaves logits bit-identical for kept ids;
2. ``save_pretrained_untied`` + ``from_pretrained`` + ``repair_sinusoidal_positions`` reloads exactly
   (and how many position tables loading left broken);
3. a shallow-decoder student (E5) saves and reloads exactly.

``--compat-shims`` patches a *copy* of older IndicTrans2 code for transformers 5 (drops the ONNX
config class, accepts ``tie_weights(**kwargs)``, adds ``GenerationMixin``). Nothing is downloaded.
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
import tempfile
from pathlib import Path


def _load(code_dir: Path, shims: bool) -> tuple[type, type]:
    pkg = Path(tempfile.mkdtemp()) / "it2code"
    pkg.mkdir(parents=True)
    for name in ("modeling_indictrans.py", "configuration_indictrans.py"):
        shutil.copy2(code_dir / name, pkg / name)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    if shims:
        cfg = pkg / "configuration_indictrans.py"
        text = cfg.read_text(encoding="utf-8")
        if "class IndicTransOnnxConfig" in text:
            text = text[: text.index("class IndicTransOnnxConfig")]
        text = "\n".join(line for line in text.splitlines() if "transformers.onnx" not in line) + "\n"
        cfg.write_text(text, encoding="utf-8")
        mod = pkg / "modeling_indictrans.py"
        mod.write_text(
            mod.read_text(encoding="utf-8").replace("def tie_weights(self):", "def tie_weights(self, *a, **k):"),
            encoding="utf-8",
        )
    sys.path.insert(0, str(pkg.parent))
    conf = importlib.import_module("it2code.configuration_indictrans")
    model = importlib.import_module("it2code.modeling_indictrans")
    cls = model.IndicTransForConditionalGeneration
    if shims and not hasattr(cls, "generate"):
        from transformers import GenerationMixin

        cls = type("IndicTransForConditionalGeneration", (cls, GenerationMixin), {})
    return conf.IndicTransConfig, cls


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--it2-code", required=True, type=Path)
    ap.add_argument("--compat-shims", action="store_true")
    args = ap.parse_args()
    import torch

    from telugu_asr.mt.indictrans2 import repair_sinusoidal_positions
    from telugu_asr.mt.it2 import save_pretrained_untied
    from telugu_asr.mt.student import make_student
    from telugu_asr.mt.vocab_trim import apply_trim, plan_trim

    config_cls, model_cls = _load(args.it2_code, args.compat_shims)
    torch.manual_seed(0)
    cfg = config_cls(
        encoder_vocab_size=60, decoder_vocab_size=40, encoder_embed_dim=16, decoder_embed_dim=16,
        encoder_layers=3, decoder_layers=4, encoder_ffn_dim=32, decoder_ffn_dim=32, encoder_attention_heads=2,
        decoder_attention_heads=2, max_source_positions=64, max_target_positions=64,
        share_decoder_input_output_embed=True, encoder_normalize_before=True, decoder_normalize_before=True,
        layernorm_embedding=True, dropout=0.0, activation_function="gelu",
    )  # fmt: skip
    model = model_cls(cfg).eval()
    ids = torch.tensor([[5, 7, 9, 11, 2]])
    mask = torch.ones_like(ids)
    dec_in = torch.tensor([[2, 4, 6, 8]])

    def logits(m: object, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return m(input_ids=x, attention_mask=mask, decoder_input_ids=dec_in).logits  # type: ignore[operator]

    results: list[tuple[str, bool, str]] = []
    before = logits(model, ids)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, **{f"p{i}": i for i in range(4, 60)}}
    plan = plan_trim(vocab, {f"p{i}": 1 for i in (5, 7, 9, 11)}, keep_ascii=False)
    apply_trim(model, plan)
    new_ids = torch.tensor([[plan.vocab[f"p{i}"] for i in (5, 7, 9, 11)] + [2]])
    trimmed = logits(model, new_ids)
    results.append(("vocabulary trimming keeps logits", torch.equal(before, trimmed), f"{60} -> {plan.size} rows"))
    with tempfile.TemporaryDirectory() as d:
        save_pretrained_untied(model, d)
        reloaded = model_cls.from_pretrained(d).eval()
        broken = repair_sinusoidal_positions(reloaded)
        same = torch.equal(trimmed, logits(reloaded, new_ids))
        results.append(("untied save + reload + repair is exact", same, f"{broken} position tables rebuilt"))
    student, rec = make_student(model, decoder_layers=2)
    with tempfile.TemporaryDirectory() as d:
        save_pretrained_untied(student, d)
        reloaded = model_cls.from_pretrained(d).eval()
        repair_sinusoidal_positions(reloaded)
        same = torch.equal(logits(student, new_ids), logits(reloaded, new_ids))
        results.append(("shallow-decoder student reloads exactly", same, f"kept decoder layers {rec['decoder_kept']}"))
    import transformers

    print(f"IndicTrans2 code: {args.it2_code}  transformers {transformers.__version__}  torch {torch.__version__}")
    for name, ok, note in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  ({note})")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
