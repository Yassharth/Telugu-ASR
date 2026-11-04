# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train,graphs]" sentencepiece protobuf transformers soundfile
pre-commit install
```

This is the CI environment: every test runs, none download a model. Model inference needs the
`models` extra and a Hugging Face login ([docs/SETUP.md](docs/SETUP.md)).

## Checks

Run these before pushing (CI runs the same on Ubuntu and Windows):

```bash
ruff check src tests tools && ruff format --check src tests tools
mypy                      # strict settings in pyproject.toml
pytest --cov              # coverage report in the terminal
```

`pre-commit run --all-files` runs ruff, mypy and the file hygiene hooks together. The mypy hook
uses the venv's `mypy`, so activate the venv first.

## Conventions

- **Typing.** Every function is annotated; `mypy` fails on untyped definitions. Prefer `Protocol`s
  for swappable components (ASR, MT, dialect head) so tests can inject fakes.
- **Heavy imports are lazy.** `torch`, `transformers`, NeMo and IndicTransToolkit are imported
  inside the functions that need them, so the text/data/eval stack imports on a plain laptop.
  `tests/test_architecture.py` enforces the package layering.
- **Tests never download models.** Use the fakes in `tests/conftest.py`, tiny randomly initialised
  models, or `pytest.importorskip` for optional extras.
- **No data in git.** Audio, transcripts, manifests, checkpoints and run outputs stay under the
  ignored `data/`, `models/` and `runs/` folders. RESPIN's licence is unconfirmed: do not commit or
  publish anything derived from it.
- **Pre-registered experiments.** Success criteria in `configs/mt_experiments.yaml` are fixed
  before results exist; do not edit a threshold after running an experiment
  ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §3.6).
- **Generated files.** `docs/graphs/` is produced by `python tools/build_graphs.py` and
  `python tools/codegraph_ts.py`; regenerate rather than hand-edit.

## Commits and pull requests

- One logical change per commit; the subject line is imperative and says what changes
  ("Validate --suffix-modes before loading the model"), the body says why.
- Add an entry under **Unreleased** in [CHANGELOG.md](CHANGELOG.md) for user-visible changes.
- A PR that changes a metric, a default or an experiment criterion must say so in its description,
  with before/after numbers where they exist.
