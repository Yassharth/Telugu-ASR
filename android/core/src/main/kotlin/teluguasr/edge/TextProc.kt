package teluguasr.edge

/**
 * Kotlin port of src/telugu_asr/edge/textproc.py: what IndicProcessor 1.1.1 + IndicTransTokenizer do for a Telugu
 * source and an English or Hindi target. Every quirk of the original is kept on purpose (see the Python module's
 * docstring); the comments below name them where they appear.
 *
 * The regexes use explicit character classes from [UnicodeTables] in place of \w, \d, \s and \b, so the results
 * do not depend on the regex engine (java.util.regex on the JVM, ICU on Android). Lengths and character tests use
 * code points, like Python's str.
 *
 * Checked against the Python code by the golden vectors (rule T1k: android/core/src/test).
 */
object TextProc {
    const val SRC_TAG = "tel_Telu"
    val TGT_TAGS: Map<String, String> = mapOf("en" to "eng_Latn", "hi" to "hin_Deva")
    const val EOS_ID = 2
    const val UNK_ID = 3
    private val SPECIAL_IDS = setOf(0, 1, 2, 3) // <s> <pad> </s> <unk>: skipped when decoding

    const val TELUGU = 0x0C00
    const val DEVANAGARI = 0x0900

    private val W = UnicodeTables.classBody("WORD")
    private val D = UnicodeTables.classBody("DIGIT")
    private val S = UnicodeTables.classBody("SPACE")
    private val BOUNDARY = "(?:(?<=[$W])(?![$W])|(?<![$W])(?=[$W]))" // \b

    private const val NBSP = "\u00A0"

    // ------------------------------------------------------------------------------------------- source side
    private val PUNC_REPLACEMENTS: List<Pair<Regex, (MatchResult) -> String>> = listOf(
        Regex("\\r") to { _ -> "" },
        Regex("\\([$S]*") to { _ -> "(" },
        Regex("[$S]*\\)") to { _ -> ")" },
        Regex("[$S]:[$S]?") to { _ -> ":" },
        Regex("[$S];[$S]?") to { _ -> ";" },
        Regex("[`\u00B4\u2018\u201A\u2019]") to { _ -> "'" },
        Regex("[\u201E\u201C\u201D\u00AB\u00BB]") to { _ -> "\"" },
        Regex("[\u2013\u2014]") to { _ -> "-" },
        Regex("\\.\\.\\.") to { _ -> "..." },
        Regex("$NBSP%") to { _ -> "%" },
        Regex("n\u00BA$NBSP") to { _ -> "n\u00BA " },
        Regex("$NBSP\u00BAC") to { _ -> " \u00BAC" },
        Regex("$NBSP[\\?!;]") to { m -> pyStrip(m.value) },
        Regex(",$NBSP") to { _ -> ", " },
    )
    private val MULTISPACE = Regex("[ ]{2,}")
    private val END_BRACKET_SPACE_PUNC = Regex("\\) ([\\.!:\\?;,])")
    private val DIGIT_SPACE_PERCENT = Regex("([$D]) %")
    private val DOUBLE_QUOT_PUNC = Regex("\"([,\\.]+)")
    private val DIGIT_NBSP_DIGIT = Regex("([$D])$NBSP([$D])")

    private val URL = Regex(
        "$BOUNDARY(?<![$W/\\.])(?:(?:https?|ftp)://)?(?:(?:[$W\\-]+\\.)+(?!\\.))" +
            "(?:[$W/\\-\\?\\#\\&\\=\\%\\.]+)+(?!\\.[$W]+)$BOUNDARY",
    )
    private val NUMERAL = Regex(
        "(~?[$D]+\\.?[$D]*[$S]?%?[$S]?-?[$S]?~?[$D]+\\.?[$D]*[$S]?%|~?[$D]+%" +
            "|[$D]+[\\-/\\.,:'][$D]+[\\-/\\.,:'\\+][$D]+(?:\\.[$D]+)?|[$D]+[\\-/\\.:'\\+][$D]+(?:\\.[$D]+)?)",
    )
    private val EMAIL = Regex("[A-Za-z0-9\\._%\\+\\-]+@[A-Za-z0-9\\.\\-]+\\.[A-Z\\|a-z]{2,}")
    private val OTHER = Regex("[A-Za-z0-9]*[\\#\\|@][$W]+")
    private val WS = Regex("[$S]+")

    // Indic digits -> ASCII, as in processor.pyx, which has no Telugu zero (U+0C66).
    private val DIGIT_TABLE: Map<Char, Char> = buildMap {
        for (zero in intArrayOf(0x09E6, 0x0AE6, 0x0CE6, 0x0966, 0x0660, 0xABF0, 0x0B66, 0x0A66, 0x1C50, 0x06F0)) {
            for (d in 0..9) put((zero + d).toChar(), '0' + d)
        }
        for (d in 1..9) put((0x0C66 + d).toChar(), '0' + d)
    }

    private val INDIC_FAILURE_CASES = listOf(
        "\u0622\u06CC \u0688\u06CC ",
        "\uABD1\uABE5\uABCF\uABD7\uABE4",
        "\u0906\u0908\u0921\u0940",
        "\u0906\u0908 . \u0921\u0940 . ",
        "\u0906\u0908 . \u0921\u0940 .",
        "\u0906\u0908. \u0921\u0940. ",
        "\u0906\u0908. \u0921\u0940.",
        "\u0906\u092F. \u0921\u0940. ",
        "\u0906\u092F. \u0921\u0940.",
        "\u0906\u092F . \u0921\u0940 . ",
        "\u0906\u092F . \u0921\u0940 .\u0906\u0907 . \u0921\u0940 . ",
        "\u0906\u0907 . \u0921\u0940 .",
        "\u0906\u0907. \u0921\u0940. ",
        "\u0906\u0907. \u0921\u0940.",
        "\u0910\u091F\u093F",
        "\u0622\u0626\u06CC \u0688\u06CC ",
        "\u1C5F\u1C6D\u1C70\u1C64 \u1C7E",
        "\u0906\u092F\u0921\u0940",
        "\u0910\u0921\u093F",
        "\u0906\u0907\u0921\u093F",
        "\u1C5F\u1C6D\u1C70\u1C64",
    )

    // The Telugu normaliser's visarga rule as indic-nlp actually compiles it: [0-\\ucf] is '0'..'\', 'u', 'c', 'f'.
    private val TE_VISARGA_QUIRK = Regex("([\\x{30}-\\x{5c}ucf]):")

    // trivial_tokenize's class: string.punctuation without the backslash, plus Indic punctuation.
    private val TOKENIZE_PUNCT: Set<Char> =
        ("!\"#\$%&'()*+,-./:;<=>?@[]^_`{|}~" + "\u0964\u0965\u1C7E\u1C7F\uAAF0\uAAF1\uABEB\uABEC\uABED\uABEE\uABEF")
            .toSet()
    private val NUM_SEQ = Regex("([0-9]+ [,\\.:/] )+[0-9]+")
    private val SPACES = Regex("[ ]+")

    /** Model input text (with language tags) and the placeholder map its translation needs back. */
    data class Prepared(val text: String, val placeholders: LinkedHashMap<String, String>)

    fun puncNorm(input: String): String {
        var text = input
        for ((pattern, repl) in PUNC_REPLACEMENTS) text = pattern.replace(text, repl)
        text = MULTISPACE.replace(text) { " " }
        text = END_BRACKET_SPACE_PUNC.replace(text) { ")" + it.groupValues[1] }
        text = DIGIT_SPACE_PERCENT.replace(text) { it.groupValues[1] + "%" }
        text = DOUBLE_QUOT_PUNC.replace(text) { it.groupValues[1] + "\"" }
        text = DIGIT_NBSP_DIGIT.replace(text) { it.groupValues[1] + "." + it.groupValues[2] }
        return pyStrip(text)
    }

    fun placeholderKeys(n: Int): List<String> {
        val keys = mutableListOf(
            "<ID$n>", "< ID$n >", "[ID$n]", "[ ID$n ]", "[ID $n]", "<ID$n]", "< ID$n]", "<ID$n ]",
            "<id$n>", "< id$n >", "[id$n]", "[ id$n ]", "[id $n]", "<id$n]", "< id$n]", "<id$n ]",
        )
        for (c in INDIC_FAILURE_CASES) {
            keys += listOf(
                "<$c$n>", "< $c$n >", "< $c $n >", "<$c $n]", "< $c $n ]", "[$c$n]", "[$c $n]",
                "[ $c$n ]", "[ $c $n ]", "$c $n", "$c$n",
            )
        }
        return keys
    }

    /** E-mails, URLs, long numerals and @/# handles -> `<IDn>`, numbered by first appearance. */
    fun wrapPlaceholders(input: String): Pair<String, LinkedHashMap<String, String>> {
        var text = input
        var serial = 1
        val table = LinkedHashMap<String, String>()
        for (pattern in listOf(EMAIL, URL, NUMERAL, OTHER)) {
            val matches = LinkedHashSet<String>()
            pattern.findAll(text).forEach { matches.add(it.value) }
            for (match in matches) {
                if (pattern === URL && pyLen(match.replace(".", "")) < 4) continue
                if (pattern === NUMERAL && pyLen(match.replace(" ", "").replace(".", "").replace(":", "")) < 4) {
                    continue
                }
                for (key in placeholderKeys(serial)) table[key] = match
                text = text.replace(match, "<ID$serial>")
                serial++
            }
        }
        text = WS.replace(text) { " " }.replace(">/", ">").replace("]/", "]")
        return text to table
    }

    /** indic-nlp's TeluguNormalizer with IndicProcessor's (default) settings. */
    fun normalizeTelugu(input: String): String {
        var text = input
        for (ch in listOf("\uFEFF", "\uFFFE", "\u2060", "\u00AD")) text = text.replace(ch, "")
        text = text.replace("\u200B", " ").replace("\u00A0", " ")
        text = text.replace("\u200C", "").replace("\u200D", "")
        text = text.replace("\uFEFF", "")
        val pairs = listOf(
            "\u201E" to "\"", "\u201C" to "\"", "\u201D" to "\"", "\u2013" to "-", "\u2014" to " - ",
            "\u00B4" to "'", "\u2018" to "'", "\u201A" to "'", "\u2019" to "'", "''" to "\"",
            "\u00B4\u00B4" to "\"", "\u2026" to "...",
        )
        for ((a, b) in pairs) text = text.replace(a, b)
        text = text.replace("\u0C64", "\u0964").replace("\u0C65", "\u0965")
        text = text.replace("\u0C46\u0C56", "\u0C48")
        return TE_VISARGA_QUIRK.replace(text) { "\\1\u0C03" } // a literal backslash-one, as the original does
    }

    fun trivialTokenize(input: String): List<String> {
        val sb = StringBuilder()
        for (c in input.replace("\t", " ")) {
            if (c in TOKENIZE_PUNCT) sb.append(' ').append(c).append(' ') else sb.append(c)
        }
        val s = SPACES.replace(sb) { " " }.trim(' ')
        val parts = StringBuilder()
        var prev = 0
        for (m in NUM_SEQ.findAll(s)) {
            if (m.range.first > prev) parts.append(s, prev, m.range.first)
            parts.append(m.value.replace(" ", ""))
            prev = m.range.last + 1
        }
        parts.append(s, prev, s.length)
        return parts.toString().split(" ")
    }

    /** indic-nlp's UnicodeIndicTransliterator: same offset in the first 0x70 code points; dandas kept. */
    fun transliterate(text: String, srcBase: Int, tgtBase: Int): String {
        val sb = StringBuilder(text.length)
        for (c in text) {
            val off = c.code - srcBase
            sb.append(if (off in 0..0x6F && c != '\u0964' && c != '\u0965') (tgtBase + off).toChar() else c)
        }
        return sb.toString()
    }

    /** Telugu text -> `"tel_Telu <tgt tag> <Devanagari-transliterated tokens>"` + placeholder map. */
    fun preprocess(text: String, tgt: String): Prepared {
        val s0 = puncNorm(text).map { DIGIT_TABLE[it] ?: it }.joinToString("")
        val (s, table) = wrapPlaceholders(s0)
        val tokens = trivialTokenize(normalizeTelugu(pyStrip(s)))
        val xl = transliterate(tokens.joinToString(" "), TELUGU, DEVANAGARI).replace(" \u094D ", "\u094D")
        return Prepared("$SRC_TAG ${TGT_TAGS.getValue(tgt)} ${pyStrip(xl)}", table)
    }

    /**
     * IndicTransTokenizer: two tags, SentencePiece pieces mapped through dict.SRC.json, then `</s>`. Truncated to
     * [maxLen] like the reference call (truncation=True, max_length=256), keeping `</s>`.
     */
    fun encode(preparedText: String, sp: SentencePiece, srcVocab: Map<String, Int>, maxLen: Int = 256): IntArray {
        val parts = preparedText.split(" ", limit = 3)
        val pieces = listOf(parts[0], parts[1]) + sp.encodeAsPieces(parts[2])
        val ids = pieces.map { srcVocab[it] ?: UNK_ID }
        return (ids.take(maxLen - 1) + EOS_ID).toIntArray()
    }

    // ------------------------------------------------------------------------------------------- target side
    private val DECODE_CLEANUP = listOf(
        " ." to ".", " ?" to "?", " !" to "!", " ," to ",", " ' " to "'", " n't" to "n't", " 'm" to "'m",
        " 's" to "'s", " 've" to "'ve", " 're" to "'re",
    )

    /** IndicTransTokenizer.batch_decode(skip_special_tokens=True, clean_up_tokenization_spaces=True). */
    fun decode(ids: IntArray, tgtPieces: Map<Int, String>): String {
        val sb = StringBuilder()
        for (i in ids) if (i !in SPECIAL_IDS) sb.append(tgtPieces[i] ?: "<unk>")
        var text = pyStrip(sb.toString().replace("\u2581", " "))
        for ((a, b) in DECODE_CLEANUP) text = text.replace(a, b)
        return text
    }

    private val UNESCAPE = listOf(
        "&bar;" to "|", "&#124;" to "|", "&lt;" to "<", "&gt;" to ">", "&bra;" to "[", "&ket;" to "]",
        "&quot;" to "\"", "&apos;" to "'", "&#91;" to "[", "&#93;" to "]", "&amp;" to "&",
    )
    private val CURRENCY_EXTRA = "([{\u00BF\u00A1".map { it.code }.toSet()
    private val IS_PUNCT = ",.?!:;\\%}])".map { it.code }.toSet()
    private val OPEN_QUOTE = "'\"\u201E\u201C`".map { it.code }.toSet()
    private val CURLY_QUOTES = "\u201E\u201C\u201D".map { it.code }.toSet()
    private val MULTI_SPACE_2 = Regex(" {2,}")

    private fun inTable(cp: Int, table: IntArray) = UnicodeTables.contains(table, cp)

    /** sacremoses 0.2.0 `MosesDetokenizer(lang="en").detokenize(tokens)`. */
    fun mosesDetokenizeEn(tokens: List<String>): String {
        var text = " ${tokens.joinToString(" ")} ".replace(" @-@ ", "-")
        for ((a, b) in UNESCAPE) text = text.replace(a, b)
        val quoteCounts = HashMap<String, Int>()
        var prepend = " "
        val out = StringBuilder()
        val toks = pySplit(text)
        for ((i, tok) in toks.withIndex()) {
            val cps = tok.codePoints().toArray()
            if (inTable(cps[0], UnicodeTables.CJK)) {
                val prevCjk = i > 0 && inTable(toks[i - 1].codePointBefore(toks[i - 1].length), UnicodeTables.CJK)
                out.append(if (prevCjk) tok else prepend + tok)
                prepend = " "
            } else if (cps.all { inTable(it, UnicodeTables.ISSC) || it in CURRENCY_EXTRA }) {
                out.append(prepend).append(tok)
                prepend = ""
            } else if (cps.all { it in IS_PUNCT }) {
                out.append(tok)
                prepend = " "
            } else if (i > 0 && cps[0] == '\''.code && cps.size > 1 && inTable(cps[1], UnicodeTables.ISALPHA)) {
                out.append(tok)
                prepend = " "
            } else if (cps.all { it in OPEN_QUOTE }) {
                val quo = if (cps.all { it in CURLY_QUOTES }) "\"" else tok
                val count = quoteCounts.getOrPut(quo) { 0 }
                if (count % 2 == 0) {
                    if (tok == "'" && i > 0 && toks[i - 1].endsWith("s")) {
                        out.append(tok)
                        prepend = " "
                    } else {
                        out.append(prepend).append(tok)
                        prepend = ""
                        quoteCounts[quo] = count + 1
                    }
                } else {
                    out.append(tok)
                    prepend = " "
                    quoteCounts[quo] = count + 1
                }
            } else {
                out.append(prepend).append(tok)
                prepend = " "
            }
        }
        return pyStrip(MULTI_SPACE_2.replace(out) { " " })
    }

    private val LEFT_ATTACH = Regex("[ ]([!%\\)\\]\\},\\.:;>\\?\u0964\u0965])")
    private val RIGHT_ATTACH = Regex("([\\#\\$\\(\\[\\{<@])[ ]")
    private val LR_ATTACH = Regex("[ ]([\\-/\\\\])[ ]")

    /** indic-nlp `trivial_detokenize_indic`, including its number-sequence loop quirk. */
    fun indicDetokenize(text: String): String {
        val parts = StringBuilder()
        var prev = 0
        for (m in NUM_SEQ.findAll(text)) {
            if (m.range.first > prev) { // the original only advances inside this branch
                parts.append(text, prev, m.range.first)
                parts.append(m.value.replace(" ", ""))
                prev = m.range.last + 1
            }
        }
        parts.append(text, prev, text.length)
        var s = parts.toString()
        s = LR_ATTACH.replace(s) { it.groupValues[1] }
        s = LEFT_ATTACH.replace(s) { it.groupValues[1] }
        s = RIGHT_ATTACH.replace(s) { it.groupValues[1] }
        for (punc in listOf("'", "\"", "`")) {
            var cnt = 0
            val buf = StringBuilder()
            for (c in s) {
                if (c == punc[0]) {
                    buf.append(if (cnt % 2 == 0) "@RA" else "@LA")
                    cnt++
                } else {
                    buf.append(c)
                }
            }
            s = buf.toString().replace("@RA ", punc).replace(" @LA", punc).replace("@RA", punc).replace("@LA", punc)
        }
        return s
    }

    /** Decoded model output -> final text: placeholders back, then Moses (English) or Indic (Hindi) detokenising. */
    fun postprocess(decoded: String, tgt: String, placeholders: Map<String, String>): String {
        var text = decoded
        for ((k, v) in placeholders) text = text.replace(k, v)
        if (tgt == "en") return mosesDetokenizeEn(text.split(" "))
        return indicDetokenize(transliterate(text, DEVANAGARI, DEVANAGARI))
    }
}
