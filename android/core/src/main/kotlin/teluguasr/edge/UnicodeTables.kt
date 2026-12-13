package teluguasr.edge

/**
 * Character classes frozen by tools/gen_unicode_tables.py (inclusive code-point ranges):
 * - the Moses detokeniser's ISALPHA, ISSC and CJK;
 * - WORD, DIGIT and SPACE, which are what the Python edge code's `regex` module matches for \w, \d and \s;
 * - PYSPACE, which is Python's str.isspace (strip, split).
 *
 * The Kotlin patterns never use \w, \d, \s or \b. Android's java.util.regex is ICU, with its own definitions and
 * Unicode version, so the patterns spell these classes out as explicit ranges and agree with the Python code on
 * every code point, on the JVM and on any Android version.
 */
object UnicodeTables {
    private val tables: Map<String, IntArray> by lazy {
        val text = UnicodeTables::class.java.getResourceAsStream("/unicode_tables.json")!!
            .use { it.readBytes().toString(Charsets.UTF_8) }
        Json.obj(text).mapValues { (_, v) ->
            val rows = v as List<*>
            val flat = IntArray(rows.size * 2)
            rows.forEachIndexed { k, r ->
                val pair = r as List<*>
                flat[2 * k] = (pair[0] as Long).toInt()
                flat[2 * k + 1] = (pair[1] as Long).toInt()
            }
            flat
        }
    }

    val ISALPHA: IntArray get() = tables.getValue("ISALPHA")
    val ISSC: IntArray get() = tables.getValue("ISSC")
    val CJK: IntArray get() = tables.getValue("CJK")
    val PYSPACE: IntArray by lazy { tables.getValue("PYSPACE") }

    /** The body of a regex character class (no brackets) for one table, as explicit \x{...} ranges. */
    fun classBody(name: String): String {
        val t = tables.getValue(name)
        val sb = StringBuilder()
        var k = 0
        while (k < t.size) {
            sb.append("\\x{").append(Integer.toHexString(t[k])).append('}')
            if (t[k + 1] != t[k]) sb.append("-\\x{").append(Integer.toHexString(t[k + 1])).append('}')
            k += 2
        }
        return sb.toString()
    }

    fun contains(table: IntArray, cp: Int): Boolean {
        var lo = 0
        var hi = table.size / 2 - 1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            when {
                cp < table[2 * mid] -> hi = mid - 1
                cp > table[2 * mid + 1] -> lo = mid + 1
                else -> return true
            }
        }
        return false
    }
}

/** Python's str.isspace for one code point. */
fun isPySpace(cp: Int): Boolean = UnicodeTables.contains(UnicodeTables.PYSPACE, cp)

/** Python's str.strip() with no argument. */
fun pyStrip(s: String): String {
    var a = 0
    var b = s.length
    while (a < b) {
        val cp = s.codePointAt(a)
        if (!isPySpace(cp)) break
        a += Character.charCount(cp)
    }
    while (b > a) {
        val cp = s.codePointBefore(b)
        if (!isPySpace(cp)) break
        b -= Character.charCount(cp)
    }
    return s.substring(a, b)
}

/** Python's str.split() with no argument: runs of whitespace, no empty strings. */
fun pySplit(s: String): List<String> {
    val out = ArrayList<String>()
    var i = 0
    var start = -1
    while (i < s.length) {
        val cp = s.codePointAt(i)
        if (isPySpace(cp)) {
            if (start >= 0) {
                out.add(s.substring(start, i))
                start = -1
            }
        } else if (start < 0) {
            start = i
        }
        i += Character.charCount(cp)
    }
    if (start >= 0) out.add(s.substring(start))
    return out
}

/** Python's len() of a str: code points. */
fun pyLen(s: String): Int = s.codePointCount(0, s.length)
