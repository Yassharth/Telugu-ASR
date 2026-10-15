# Glossary

Technical and linguistic terms as used in this repo.

| Term | Meaning here |
|---|---|
| Anusvara (ం, U+0C02) | Nasal sign; often written instead of a homorganic nasal + virama (సంబంధం ≈ సమ్బంధం). Folded by PS-WER only when place-matched. |
| Arasunna (ఁ, U+0C01) | Half-nasal, largely archaic; dropped by PS-WER folding. |
| ఱ (U+0C31) | Archaic ṟa; modern spelling uses ర. Folded by PS-WER. |
| Virama (్, U+0C4D) | Vowel-killer forming conjuncts. Never stripped. |
| ZWJ / ZWNJ | Zero-width joiner/non-joiner; can change conjunct rendering. Kept for MT, stripped for scoring. |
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
| Glossary | Domain TSV; hits are forced to the target-language term through sentinels. |
| IndicProcessor | IndicTransToolkit pre/post-processor required for reference-equivalent IndicTrans2 output. |
| Manifest | JSONL, one utterance per line, NeMo-compatible core fields plus speaker/dialect metadata. |
| Paired comparison | Same utterances, two systems; Δ per dialect with joint speaker resampling. |
| PS-WER v0 | Phonetically-tolerant WER: benign spelling variants cost 0; everything else costs 1. |
| Sentinel | `XPH<n>X` token standing in for a protected span during MT. |
| Speaker-cluster bootstrap | Resampling speakers, not utterances, for confidence intervals. |
| W8A8 / dynamic INT8 | 8-bit weights and activations / 8-bit weights with on-the-fly activation quantization. |
