# Glossary

Technical and linguistic terms as used in this repo.

| Term | Meaning here |
|---|---|
| Anusvara (ం, U+0C02) | Nasal sign; often written instead of a homorganic nasal + virama (సంబంధం ≈ సమ్బంధం). Folded by PS-WER only when place-matched. |
| Arasunna (ఁ, U+0C01) | Half-nasal, largely archaic; dropped by PS-WER folding. |
| ఱ (U+0C31) | Archaic ṟa; modern spelling uses ర. Folded by PS-WER. |
| Virama (్, U+0C4D) | Vowel-killer forming conjuncts. Never stripped. |
| ZWJ / ZWNJ | Zero-width joiner/non-joiner; can change conjunct rendering. Kept in the transcript, stripped for scoring; IndicProcessor strips them before IndicTrans2 and glossary matching ignores them. |
| Agglutination | Suffixes attach to stems (వరి + లో → వరిలో); Telugu averages 6.87 chars/word. Drives OOV and word-boundary errors. |
| Cascade | ASR then MT as separate models (this repo), vs end-to-end speech translation. |
| CTC / RNNT | The two decode heads on IndicConformer's shared encoder; switchable via `asr.decoder`. |
| CER-no-space | Character error rate with spaces removed; insensitive to word-boundary choices. |
| chrF++ | Character n-gram F-score with word bigrams; IndicTrans2's reported metric. |
| CMI | Code-mixing index: 100 × (1 − dominant-language words / language words). |
| D1–D4 | RESPIN Telugu dialects: D1 Central/Coastal (Guntur, Krishna), D2 Southern (Chittoor, Anantapur), D3 Telangana (Karimnagar, Nalgonda), D4 Utterandhra (Srikakulam, Vizag). |
| dialect3 | Optional 3-way grouping (coastal_andhra / rayalaseema / telangana). D1+D4 → coastal is a judgement call. |
| DID | Dialect identification. |
| Disparity | Max − min per-dialect error rate (points), reported with a bootstrap CI. |
| English-span EM | Fraction of reference Latin-script words reproduced exactly in the hypothesis (CoSTA). |
| Glossary | Domain TSV; hits (stem + known suffix, see Suffix mode and Stem variant) are forced to the target-language term through sentinels. |
| IndicProcessor | IndicTransToolkit pre/post-processor required for reference-equivalent IndicTrans2 output; transliterates Telugu to Devanagari and wraps numbers/URLs as `<ID n>` (inference mode). |
| Manifest | JSONL, one utterance per line, NeMo-compatible core fields plus speaker/dialect metadata. |
| Paired comparison | Same utterances, two systems; Δ per dialect with joint speaker resampling. |
| PS-WER v0 | Phonetically-tolerant WER: benign spelling variants cost 0; everything else costs 1. |
| Sentinel | `XPH<n>X` token standing in for a protected span during MT. |
| Speaker-cluster bootstrap | Resampling speakers, not utterances, for confidence intervals. |
| W8A8 / dynamic INT8 | 8-bit weights and activations / 8-bit weights with on-the-fly activation quantization. |
| Akshara | Orthographic syllable: consonant (+ conjoined consonants via virama) + vowel sign + nasal/visarga marks (స్త్రీ, పం). `text/akshara.py`; never split by truncation. |
| Script unification | IndicProcessor transliterates Telugu to Devanagari (code-point offset) before IndicTrans2's SentencePiece, so the encoder sees Devanagari pieces shared with Hindi/Marathi. |
| Fertility | SentencePiece pieces per word (Indic words only in `tokstats`). |
| Mid-akshara cut | A piece boundary inside an akshara (vowel sign, virama or conjunct partner separated from its consonant). |
| Suffix alignment | Share of suffixed words whose segmentation has a boundary exactly at stem\|suffix. |
| Stem inconsistency | Share of stems seen in ≥ 2 surface forms whose stem pieces differ across forms (वरि \| लो vs व \| रिकि). |
| Suffix mode | Glossary sentinel handling of a case/plural suffix: `attach` (`XPH0Xలో`, default), `separate` (`XPH0X లో`), `swallow` (`XPH0X`, ablation). Experiment E2. |
| Stem variant | Oblique or plural stem a glossary term takes before suffixes (పొలం → పొలా-, పొలాని-; స్నేహితుడు → స్నేహితుని-); regular classes generated, irregular ones in the TSV's fifth column. |
| Sandhi | Sound change at a morpheme boundary (ఇంటి + లో → ఇంట్లో; ఊరికి + వెళ్ళాను → ఊరికెళ్ళాను). |
| SentencePiece sampling | Subword regularisation: a different segmentation of the same text each time it is seen (Unigram lattice sampling, or BPE-dropout for BPE models). Source side only, training only (E3). |
| Experience replay | Mixing a share of general-domain pairs into every fine-tuning batch to limit forgetting. |
| Model soup | Weight-space interpolation between the original and the fine-tuned model. |
| Sequence-level KD | Training a student on the teacher's beam outputs instead of human references. |
| Deep encoder / shallow decoder | Many encoder layers, few decoder layers: the encoder runs once in parallel, the decoder once per output token (E5). |
| Vocabulary trimming | Dropping embedding rows for pieces a language never uses; specials keep ids 0–3 (E4). |
| Pseudo-reference | A teacher translation of the gold transcript used as the reference for ASR-hypothesis input (RESPIN has no translations). |
| Pre-registration | Success criteria fixed in `configs/mt_experiments.yaml` before results exist; `telugu-asr prereg` checks them. |
| Probe set / minimal pair | Telugu sentences with regex checks on the translation; a minimal pair differs in one morpheme (బడిలో / బడికి). Draft, review pending. |
