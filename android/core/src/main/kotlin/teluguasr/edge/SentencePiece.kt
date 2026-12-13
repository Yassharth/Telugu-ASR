package teluguasr.edge

import java.io.ByteArrayOutputStream
import java.util.PriorityQueue

/**
 * SentencePiece BPE encoding (sentencepiece 0.2.0's normalizer.cc + bpe_model.cc), reading the `.model` protobuf
 * directly. It covers what IndicTrans2's source model uses and refuses anything else: BPE, a precompiled
 * normalisation charsmap (nmt_nfkc), dummy prefix, extra-whitespace removal, whitespace escaped as U+2581,
 * user-defined symbols; no byte fallback, no whitespace-as-suffix, no UNUSED pieces.
 *
 * [encodeAsPieces] returns what Python's `sp.encode(text, out_type=str)` returns: piece strings, with an unknown
 * character kept as its own text.
 */
class SentencePiece(model: ByteArray) {
    private val pieceIds = HashMap<String, Int>() // NORMAL and USER_DEFINED pieces, as sentencepiece's pieces_
    private val scores: FloatArray
    private val userDefined = ArrayList<ByteArray>() // UTF-8 of the user-defined symbols
    private val userDefinedStrings = ArrayList<String>()
    private val trie: IntArray // darts-clone double array of the charsmap
    private val normalized: ByteArray // NUL-terminated replacement strings the trie points into
    private val addDummyPrefix: Boolean
    private val removeExtraWhitespaces: Boolean
    private val escapeWhitespaces: Boolean
    val size: Int

    init {
        val pieces = ArrayList<Triple<String, Float, Int>>()
        var trainer: ByteArray? = null
        var normalizer: ByteArray? = null
        Proto(model).forEach { field, r ->
            when (field) {
                1 -> pieces.add(readPiece(r.bytes()))
                2 -> trainer = r.bytes()
                3 -> normalizer = r.bytes()
                else -> r.skip()
            }
        }
        var modelType = 1
        var byteFallback = false
        var wsSuffix = false
        Proto(trainer ?: ByteArray(0)).forEach { field, r ->
            when (field) {
                3 -> modelType = r.varint().toInt()
                24 -> wsSuffix = r.varint() != 0L
                35 -> byteFallback = r.varint() != 0L
                else -> r.skip()
            }
        }
        require(modelType == 2) { "not a BPE model (model_type $modelType)" }
        require(!byteFallback && !wsSuffix) { "byte_fallback and treat_whitespace_as_suffix are not supported" }
        var charsmap = ByteArray(0)
        var dummy = true
        var removeWs = true
        var escapeWs = true
        Proto(normalizer ?: ByteArray(0)).forEach { field, r ->
            when (field) {
                2 -> charsmap = r.bytes()
                3 -> dummy = r.varint() != 0L
                4 -> removeWs = r.varint() != 0L
                5 -> escapeWs = r.varint() != 0L
                else -> r.skip()
            }
        }
        addDummyPrefix = dummy
        removeExtraWhitespaces = removeWs
        escapeWhitespaces = escapeWs
        require(charsmap.size > 4) { "no precompiled charsmap" }
        val trieSize = (charsmap[0].toInt() and 0xFF) or ((charsmap[1].toInt() and 0xFF) shl 8) or
            ((charsmap[2].toInt() and 0xFF) shl 16) or ((charsmap[3].toInt() and 0xFF) shl 24)
        require(trieSize in 1 until charsmap.size - 4 && trieSize % 4 == 0) { "bad charsmap" }
        trie = IntArray(trieSize / 4) { k ->
            val o = 4 + 4 * k
            (charsmap[o].toInt() and 0xFF) or ((charsmap[o + 1].toInt() and 0xFF) shl 8) or
                ((charsmap[o + 2].toInt() and 0xFF) shl 16) or ((charsmap[o + 3].toInt() and 0xFF) shl 24)
        }
        normalized = charsmap.copyOfRange(4 + trieSize, charsmap.size)

        scores = FloatArray(pieces.size)
        pieces.forEachIndexed { id, (piece, score, type) ->
            scores[id] = score
            when (type) {
                NORMAL, USER_DEFINED -> require(pieceIds.put(piece, id) == null) { "duplicate piece $piece" }
                UNKNOWN, CONTROL -> {}
                else -> error("piece type $type is not supported")
            }
            if (type == USER_DEFINED) {
                userDefined.add(piece.toByteArray(Charsets.UTF_8))
                userDefinedStrings.add(piece)
            }
        }
        size = pieces.size
    }

    // ------------------------------------------------------------------------------------------ normaliser
    /** Normalizer::Normalize: charsmap rules, dummy prefix, whitespace handling; spaces become U+2581. */
    fun normalize(text: String): String {
        val input = text.toByteArray(Charsets.UTF_8)
        var pos = 0
        if (input.isEmpty()) return ""
        if (removeExtraWhitespaces) {
            while (pos < input.size) {
                val p = normalizePrefix(input, pos)
                if (!(p.len == 1 && p.src[p.off] == SPACE)) break
                pos += p.consumed
            }
        }
        if (pos == input.size) return ""
        val out = ByteArrayOutputStream(input.size * 3)
        if (addDummyPrefix) addWs(out)
        var isPrevSpace = removeExtraWhitespaces
        while (pos < input.size) {
            val p = normalizePrefix(input, pos)
            var off = p.off
            var len = p.len
            if (isPrevSpace) {
                while (len > 0 && p.src[off] == SPACE) {
                    off++
                    len--
                }
            }
            if (len > 0) {
                for (k in off until off + len) {
                    if (escapeWhitespaces && p.src[k] == SPACE) out.write(SPACE_SYMBOL) else out.write(p.src[k].toInt())
                }
                isPrevSpace = p.src[off + len - 1] == SPACE
            }
            pos += p.consumed
            if (!removeExtraWhitespaces) isPrevSpace = false
        }
        var bytes = out.toByteArray()
        if (removeExtraWhitespaces) {
            val space = if (escapeWhitespaces) SPACE_SYMBOL else byteArrayOf(SPACE)
            var end = bytes.size
            while (end >= space.size && (0 until space.size).all { bytes[end - space.size + it] == space[it] }) {
                end -= space.size
            }
            bytes = bytes.copyOf(end)
        }
        return String(bytes, Charsets.UTF_8)
    }

    private fun addWs(out: ByteArrayOutputStream) {
        if (escapeWhitespaces) out.write(SPACE_SYMBOL) else out.write(SPACE.toInt())
    }

    private class Prefix(val src: ByteArray, val off: Int, val len: Int, val consumed: Int)

    /** Normalizer::NormalizePrefix: user-defined symbol, else the longest charsmap rule, else one character. */
    private fun normalizePrefix(input: ByteArray, pos: Int): Prefix {
        val ud = userDefinedMatch(input, pos)
        if (ud > 0) return Prefix(input, pos, ud, ud)
        var longestLength = 0
        var longestValue = 0
        // darts-clone commonPrefixSearch from the root
        var id = 0
        var unit = trie[id]
        id = id xor offset(unit)
        var i = pos
        while (i < input.size) {
            val c = input[i].toInt() and 0xFF
            id = id xor c
            if (id < 0 || id >= trie.size) break
            unit = trie[id]
            if (label(unit) != c) break
            id = id xor offset(unit)
            if (hasLeaf(unit)) {
                val length = i + 1 - pos
                if (longestLength == 0 || length > longestLength) {
                    longestLength = length
                    longestValue = value(trie[id])
                }
            }
            i++
        }
        if (longestLength == 0) {
            val n = utf8Length(input, pos)
            return if (n == 0) Prefix(REPLACEMENT, 0, REPLACEMENT.size, 1) else Prefix(input, pos, n, n)
        }
        var end = longestValue
        while (normalized[end] != 0.toByte()) end++
        return Prefix(normalized, longestValue, end - longestValue, longestLength)
    }

    private fun userDefinedMatch(input: ByteArray, pos: Int): Int {
        var best = 0
        for (u in userDefined) {
            if (u.size > best && pos + u.size <= input.size && (u.indices).all { input[pos + it] == u[it] }) {
                best = u.size
            }
        }
        return best
    }

    // ------------------------------------------------------------------------------------------------- BPE
    private class Pair(val left: Int, val right: Int, val score: Float, val size: Int)

    /** Pieces of one sentence, as Python's `sp.encode(text, out_type=str)`. */
    fun encodeAsPieces(text: String): List<String> {
        val norm = normalize(text)
        if (norm.isEmpty()) return emptyList()
        // Split into characters; a user-defined symbol stays one frozen symbol.
        val start = ArrayList<Int>()
        val len = ArrayList<Int>()
        val freeze = ArrayList<Boolean>()
        var i = 0
        while (i < norm.length) {
            var n = 0
            for (u in userDefinedStrings) if (u.length > n && norm.startsWith(u, i)) n = u.length
            val frozen = n > 0
            if (!frozen) n = Character.charCount(norm.codePointAt(i))
            start.add(i)
            len.add(n)
            freeze.add(frozen)
            i += n
        }
        val count = start.size
        val prev = IntArray(count) { it - 1 }
        val next = IntArray(count) { if (it + 1 < count) it + 1 else -1 }
        val size = len.toIntArray()
        val agenda = PriorityQueue<Pair> { a, b ->
            when {
                a.score > b.score -> -1
                a.score < b.score -> 1
                else -> a.left.compareTo(b.left) // equal scores: the leftmost pair first
            }
        }

        fun maybeAdd(left: Int, right: Int) {
            if (left == -1 || right == -1 || freeze[left] || freeze[right]) return
            val piece = norm.substring(start[left], start[left] + size[left] + size[right])
            val id = pieceIds[piece] ?: return
            agenda.add(Pair(left, right, scores[id], piece.length))
        }

        for (k in 1 until count) maybeAdd(k - 1, k)
        while (agenda.isNotEmpty()) {
            val top = agenda.poll()
            if (size[top.left] == 0 || size[top.right] == 0 || size[top.left] + size[top.right] != top.size) continue
            size[top.left] += size[top.right]
            next[top.left] = next[top.right]
            if (next[top.right] >= 0) prev[next[top.right]] = top.left
            size[top.right] = 0
            maybeAdd(prev[top.left], top.left)
            maybeAdd(top.left, next[top.left])
        }
        val out = ArrayList<String>()
        var k = 0
        while (k != -1) {
            out.add(norm.substring(start[k], start[k] + size[k]))
            k = next[k]
        }
        return out
    }

    /** Piece id, or the unknown id (0) for a piece outside the vocabulary. */
    fun pieceToId(piece: String): Int = pieceIds[piece] ?: 0

    companion object {
        private const val NORMAL = 1
        private const val UNKNOWN = 2
        private const val CONTROL = 3
        private const val USER_DEFINED = 4
        private const val SPACE: Byte = 0x20
        private val SPACE_SYMBOL = byteArrayOf(0xE2.toByte(), 0x96.toByte(), 0x81.toByte()) // U+2581
        private val REPLACEMENT = byteArrayOf(0xEF.toByte(), 0xBF.toByte(), 0xBD.toByte()) // U+FFFD

        private fun hasLeaf(unit: Int) = (unit ushr 8) and 1 == 1
        private fun value(unit: Int) = unit and 0x7FFFFFFF
        private fun label(unit: Int) = unit and (0x80000000.toInt() or 0xFF)
        private fun offset(unit: Int) = (unit ushr 10) shl ((unit and (1 shl 9)) ushr 6)

        /** Length of the valid UTF-8 character at [pos], or 0 if it is malformed (string_util::IsValidDecodeUTF8). */
        private fun utf8Length(b: ByteArray, pos: Int): Int {
            val c = b[pos].toInt() and 0xFF
            val n = when {
                c < 0x80 -> return 1
                c in 0xC2..0xDF -> 2
                c in 0xE0..0xEF -> 3
                c in 0xF0..0xF4 -> 4
                else -> return 0
            }
            if (pos + n > b.size) return 0
            for (k in 1 until n) if ((b[pos + k].toInt() and 0xC0) != 0x80) return 0
            val cp = when (n) {
                2 -> ((c and 0x1F) shl 6) or (b[pos + 1].toInt() and 0x3F)
                3 -> ((c and 0x0F) shl 12) or ((b[pos + 1].toInt() and 0x3F) shl 6) or (b[pos + 2].toInt() and 0x3F)
                else -> ((c and 0x07) shl 18) or ((b[pos + 1].toInt() and 0x3F) shl 12) or
                    ((b[pos + 2].toInt() and 0x3F) shl 6) or (b[pos + 3].toInt() and 0x3F)
            }
            val minimum = when (n) {
                2 -> 0x80
                3 -> 0x800
                else -> 0x10000
            }
            return if (cp < minimum || cp > 0x10FFFF || cp in 0xD800..0xDFFF) 0 else n
        }

        private fun readPiece(b: ByteArray): Triple<String, Float, Int> {
            var piece = ""
            var score = 0f
            var type = NORMAL
            Proto(b).forEach { field, r ->
                when (field) {
                    1 -> piece = String(r.bytes(), Charsets.UTF_8)
                    2 -> score = Float.fromBits(r.fixed32())
                    3 -> type = r.varint().toInt()
                    else -> r.skip()
                }
            }
            return Triple(piece, score, type)
        }
    }
}

/** Just enough of the protobuf wire format to read a SentencePiece model. */
internal class Proto(private val b: ByteArray) {
    private var pos = 0
    private var wireType = 0

    fun forEach(action: (field: Int, reader: Proto) -> Unit) {
        while (pos < b.size) {
            val tag = varint()
            wireType = (tag and 7).toInt()
            action((tag ushr 3).toInt(), this)
        }
    }

    fun varint(): Long {
        var result = 0L
        var shift = 0
        while (true) {
            val c = b[pos++].toInt() and 0xFF
            result = result or ((c and 0x7F).toLong() shl shift)
            if (c < 0x80) return result
            shift += 7
        }
    }

    fun fixed32(): Int {
        val v = (b[pos].toInt() and 0xFF) or ((b[pos + 1].toInt() and 0xFF) shl 8) or
            ((b[pos + 2].toInt() and 0xFF) shl 16) or ((b[pos + 3].toInt() and 0xFF) shl 24)
        pos += 4
        return v
    }

    fun bytes(): ByteArray {
        val n = varint().toInt()
        val out = b.copyOfRange(pos, pos + n)
        pos += n
        return out
    }

    fun skip() {
        when (wireType) {
            0 -> varint()
            1 -> pos += 8
            2 -> {
                val n = varint().toInt() // read first: `pos += varint()` would use pos from before the length
                pos += n
            }
            5 -> pos += 4
            else -> error("unsupported wire type $wireType")
        }
    }
}
