# Evidence index

Design decisions in this repo cite four audits stored in the claude.ai project "Telugu Speech
Translation Tool". Keys used in the docs:

| Key | Project doc | What it covers |
|---|---|---|
| [asr-architecture-audit] | `claude/asr-architecture-audit.md` | ASR families, agglutination, Telugu optimisation plan, INT8 evidence |
| [translation-model-audit] | `claude/translation-model-audit.md` | IndicTrans2 vs NLLB/Sarvam/Krutrim/Bodhan, edge fit, CoSTA, TeluguST-46 |
| [scratch-vs-finetune] | `claude/scratch-vs-finetune-analysis.md` | RESPIN contents, scratch vs fine-tune parity, OOD collapse |
| [frontier-architecture-audit] | `claude/frontier-architecture-audit.md` | Frontier LLM architectures; Dravidian Belebele gap below 4B |

Underlying primary sources (papers/model cards) are listed at the bottom of each audit. Numbers
copied into this repo:

| Claim | Number | Key |
|---|---|---|
| IT2-1.1B te→en chrF++ (IN22-Gen / FLORES / IN22-Conv) | 64.8 / 66.1 / 52.9 | translation-model-audit |
| IT2 conversational drop te→en | −13.2 chrF++ (FLORES → IN22-Conv) | translation-model-audit |
| IT2-Dist-200M community INT8 ONNX | 257 MB, RAM < 300 MB, accuracy unmeasured | translation-model-audit |
| Cascade vs E2E, code-switched Te–En (CoSTA BLEU) | IT cascade 15.65, Seamless 26.77; English-span EM 8.9% vs 54.3% | translation-model-audit |
| Cascade vs E2E, dialectal read Te (TeluguST-46 BLEU) | cascade 24.0, best Seamless 17.1 | translation-model-audit |
| RESPIN Telugu | 1,675.50 h; 4 dialects; 1,848/80/160 train/dev/test speakers | scratch-vs-finetune |
| RESPIN benchmark subset | 155.89 h, 95,280 utts, 19,056 unique sentences | scratch-vs-finetune |
| Scratch vs fine-tuned on RESPIN Te | E-Branchformer 21.64 vs SPRING-Data2Vec 21.17 WER | scratch-vs-finetune |
| RESPIN-only Whisper-small OOD | 27.61 in-domain; FLEURS 44.40; Vaani 71.68 | scratch-vs-finetune |
| Telugu lexical stats | 6.87 chars/word, TTR 0.17 | asr-architecture-audit |
| Telugu Whisper error pattern | known-word errors 16.80 of 23.31 WER (72%) | asr-architecture-audit |
| Conformer-Large W8A8 (LibriSpeech test-other) | +0.87 WER | asr-architecture-audit |
| Community IndicConformer-600M INT8 | 15.08 → 29.39 WER | earlier project chat (transcription audit); re-verify |

Items marked "earlier project chat" are not in the knowledge base as documents.
