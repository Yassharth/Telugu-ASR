"""Edge-deployable, dialect-aware Telugu speech translation.

Heavy dependencies (torch, transformers, NeMo) are imported lazily inside the modules that
need them, so the text, data and evaluation stack imports cleanly on a CPU-only laptop or CI.
"""

__version__ = "0.1.0"
