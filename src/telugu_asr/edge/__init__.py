"""Edge speech-translation runtime (docs/TRANSLATION.md).

Self-contained on purpose: nothing here imports the rest of ``telugu_asr``, so the folder can be copied into a
device bundle as is. Runtime dependencies: ``regex`` (text processing) and, for the runner, ``numpy``,
``onnxruntime``, ``sentencepiece`` and ``sherpa-onnx``.
"""
