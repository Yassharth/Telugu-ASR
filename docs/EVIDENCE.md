# Evidence index

Design decisions in this repo cite five audits stored in the claude.ai project "Telugu Speech
Translation Tool". Keys used in the docs:

| Key | Project doc | What it covers |
|---|---|---|
| [asr-architecture-audit] | `claude/asr-architecture-audit.md` | ASR families, agglutination, Telugu optimisation plan, INT8 evidence |
| [translation-model-audit] | `claude/translation-model-audit.md` | IndicTrans2 vs NLLB/Sarvam/Krutrim/Bodhan, edge fit, CoSTA, TeluguST-46 |
| [scratch-vs-finetune] | `claude/scratch-vs-finetune-analysis.md` | RESPIN contents, scratch vs fine-tune parity, OOD collapse |
| [frontier-architecture-audit] | `claude/frontier-architecture-audit.md` | Frontier LLM architectures; Dravidian Belebele gap below 4B |
| [agglutination-mt-research] | `claude/agglutination-mt-research.md` | Agglutination in encoder–decoder MT: where it hits IT2, segmentation/sampling/terminology/student evidence, E1–E8 plan |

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
| IT2-Dist-200M te→en, IN22-Gen chrF++ | 63.0 (teacher 64.8; −1.8 vs −0.9 average Indic→En distillation loss) | agglutination-mt-research (IT2 Table 22) |
| IT2-Dist-200M shape | 18 + 18 layers, d 512, FFN 2048, 8 heads; vocab 122,706 src / 32,296 tgt (tied); 211.78M params, 37.5% embeddings (Indic table 29.7%) | agglutination-mt-research (config.json) |
| IT2 Indic-Indic-Dist size | 320.86M (config) vs "about 350M" (IT2 §7.5.2): unreconciled | agglutination-mt-research |
| Telugu BPE fertility (proxy for IT2) | 2.85 tokens/word at 128K (32K: 3.61, 256K: 2.67); Unigram higher at equal size | agglutination-mt-research (arXiv 2508.06533) |
| Deep encoder / shallow decoder | 12-1 vs 6-6: 2.7–2.9× at batch 1, equal or better BLEU (GPU, with KD; 12-1 without KD −1.4 BLEU); only CPU figure: +24% sent/s at −2.7 BLEU | agglutination-mt-research (Kasai et al. 2021; arXiv 2109.04030) |
| Subword regularisation | +1 to +2 BLEU except WMT14 en→cs; "especially low resource and out-of-domain" (abstract-level) | agglutination-mt-research (Kudo 2018) |
| BPE-dropout | > 1.5 BLEU on 6 directions, 0.5–1.4 on others, worse on En-Ja | agglutination-mt-research (Provilkov et al. 2020) |
| Morphology-aware source input | char-trigram composition +1.71 to +2.48 BLEU over subword embeddings, low-resource Ar/Cs/De/It/Tr→En (abstract) | agglutination-mt-research (Ataman & Federico 2018) |
| Character-level MT | "neither better domain robustness, nor better morphological generalization"; more robust to source noise | agglutination-mt-research (Libovický et al. 2022) |
| Lemma-annotated terminology | up to +7 BLEU; +47.7% absolute term accuracy into Latvian | agglutination-mt-research (Bergmanis & Pinnis 2021) |
| Fine-tuning distilled IT2 on seed data | "not so beneficial" | agglutination-mt-research (IT2 TMLR) |
| IndicProcessor (IndicTransToolkit 1.1.1) | Telugu → Devanagari offset transliteration before SentencePiece; ZWJ/ZWNJ stripped; numerals/URLs → `<ID n>` maps in a FIFO popped by postprocess | read from `processor.pyx` and IndicNLP 0.92 for this repo |

Items marked "abstract-level" were read from abstracts or snippets only; the research report lists the
PDFs to upload before those numbers are cited in a paper.

Items marked "earlier project chat" are not in the knowledge base as documents.
