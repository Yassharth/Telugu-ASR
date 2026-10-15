# Decision log (ADR-lite)

Each entry: decision, alternatives, evidence, and what would reverse it.

## ADR-001 Cascade ASR → MT
- **Decision:** IndicConformer → IndicTrans2.
- **Alternatives:** Seamless/SONAR end-to-end; CoSTA-style speech–text interleaving.
- **Evidence:** cascade +6.9 BLEU on dialectal read Telugu; −11.12 BLEU on code-switched [translation-model-audit].
- **Reverse if:** code-switched field data dominates the target use case and an edge-sized E2E model with a permissive licence appears.

## ADR-002 IndicConformer as ASR family
- **Decision:** 600M multilingual for zero-shot pilots; Telugu-only NeMo model (size not verified) for fine-tuning and INT8.
- **Alternatives:** Whisper fine-tunes (vasista22), SraVaani-1.0, Indic-Transcribe-core (gated, 1.2B), from-scratch E-Branchformer.
- **Evidence:** RESPIN in-domain parity between scratch and fine-tuned (21.17–21.92); Whisper-small worst among tuned models (27.82) [scratch-vs-finetune].
- **Reverse if:** the same-scorer baseline (roadmap phase 2) shows SraVaani or a scratch model within the pre-registered tolerance at smaller size.

## ADR-003 Decoupled dialect-ID head
- **Decision:** separate TDNN + attentive-stats head on log-mel (729,796 params, traced in docs/GRAPHS.md).
- **Alternatives:** dialect token prefix in ASR target; Kumar et al. fusion; Prabhu et al. accent codebooks; adversarial accent-invariance.
- **Evidence:** prefix methods hurt ASR on wrong guesses; adversarial training underperformed codebooks on seen (14.0 vs 13.6) and unseen (23.4 vs 22.9) accents (earlier project chat).
- **Reverse if:** encoder-embedding DID beats the log-mel head by a margin worth its cost, or conditioning ASR on dialect measurably reduces disparity.

## ADR-004 IndicTrans2-Dist-200M for te→en
- **Decision:** 200M distilled, MIT; 1.1B as teacher/ceiling.
- **Alternatives:** NLLB (CC-BY-NC, ruled out), Sarvam-Translate (4B, GPL-3.0, −11.7 chrF++ te→en), Krutrim (gated licence), Bodhan (7.94B).
- **Evidence:** [translation-model-audit] Table 3.
- **Reverse if:** INT8 Dist-200M loses more than the tolerated chrF++ on IN22-Conv.

## ADR-005 RESPIN as primary training/eval data
- **Decision:** RESPIN (4 labelled dialects, speaker-disjoint) for dialect analysis; mix Vaani / IndicVoices / Kathbath for spontaneous speech.
- **Evidence:** labelled dialects are the scarce asset; RESPIN-only models collapse out of domain [scratch-vs-finetune].
- **Open:** licence; sentence overlap between train and test; IIITH-CSTD access.

## ADR-006 Measurement before modelling
- **Decision:** the first deliverable is the per-dialect evaluation harness with speaker-cluster CIs and paired tests, not a trained model.
- **Rationale:** every downstream claim (INT8 safe? RNNT fairer? fine-tune helped?) needs it.

## ADR-007 Sentinel protection for structural tokens and glossary
- **Decision:** `XPH<n>X` sentinels, tolerant restore, append-on-drop.
- **Open:** sentinel survival rate through IndicProcessor + IndicTrans2 must be measured (roadmap phase 3).
