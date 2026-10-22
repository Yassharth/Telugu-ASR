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
- **Open:** sentinel survival rate through IndicProcessor + IndicTrans2 must be measured (roadmap phase 3);
  `probe --glossary` now reports it per suffix mode (E2).

## ADR-008 Agglutination is handled on the MT encoder side, retrofit before retrain
- **Decision:** keep IndicTrans2-Dist and its tokenizer; add measurement (E1, E6), input-side fixes
  (E2 glossary suffix modes, E8 canonicalisation), subword-regularised fine-tuning (E3) and
  vocabulary trimming (E4) before any architecture change. A deep-encoder/shallow-decoder student
  (E5) is the only retrain on the plan.
- **Alternatives:** morphology-aware or grapheme-aware tokenizer with re-distillation (E7);
  character/byte encoders; segmental or latent-morphology decoders.
- **Evidence:** the measured te→en losses are register (−13.2 chrF++ FLORES → IN22-Conv) and
  distillation (−1.8 on IN22-Gen), not segmentation; best published morphology-input gains are
  1.71–2.48 BLEU, low-resource only, never on Telugu; character models show "neither better domain
  robustness, nor better morphological generalization" [agglutination-mt-research].
- **Reverse if:** an E1 trigger fires (stem inconsistency > 15%, or a dialect > 1.10× D1 pieces per
  word), which starts E7.

## ADR-009 Glossary suffix handling is a pre-registered research variable
- **Decision:** `text.glossary_suffix_mode` = `attach` (sentinel + suffix glued, the previous
  behaviour) stays the default; `separate` and `swallow` exist for E2.
- **Why not switch now:** IT2 never saw `XPH0X లో` in training; `attach` keeps the suffix
  word-internal as in training text. Whether either beats `swallow` (and whether `separate` beats
  `attach`) is measured, with thresholds fixed in `configs/mt_experiments.yaml` before running.
- **Reverse if:** E2b passes (≥ +5 case points, chrF++ ≥ −0.3, sentinel survival ≥ −2 vs attach).

## ADR-010 MT-input canonicalisation is opt-in and never touches the transcript
- **Decision:** `canonicalize_for_mt` (nasal + virama → anusvara, re-attach bound suffixes ASR
  split off) runs only on the copy sent to MT, behind two config flags; the reported transcript
  keeps the ASR spelling. The nasal rule is shared with PS-WER (`text/orthography.py`).
- **Evidence:** none published for this effect; E8 measures it on ASR input and FLORES.
- **Reverse if:** E8 passes; then enable by default for te→en.

## ADR-011 Latency lever is decoder depth, not finer units
- **Decision:** E5 builds 18-2 / 18-4 students from IT2-Dist and trains them on teacher outputs.
- **Evidence:** 12-1 vs 6-6 at 2.7–2.9× batch-1 speed with equal or better BLEU (GPU, with
  distillation; the only CPU figure found is +24% sentences/s with −2.7 BLEU); byte input would be
  ~7.6× longer and exceed the 256-position limit [agglutination-mt-research].
- **Risk:** the published speedups are GPU numbers and need KD data at scale; E5's criterion is a
  measured CPU speedup (≥ 1.5×) with ≤ 1.0 chrF++ loss.

## ADR-012 MT experiments are pre-registered and checked mechanically
- **Decision:** `configs/mt_experiments.yaml` holds every success criterion as an expression over
  result files; `telugu-asr prereg` reports PASS / FAIL / MISSING per criterion and a verdict per
  experiment. Thresholds from the research report are `origin: report`; ones added with the
  implementation (E2b, E8) are `origin: implementation` and should be confirmed before the first run.
- **Rule:** a threshold is never edited after results exist; a new version is added instead.
