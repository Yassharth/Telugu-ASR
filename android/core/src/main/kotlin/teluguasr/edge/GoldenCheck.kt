package teluguasr.edge

import java.io.File
import java.io.InputStream
import java.util.Locale
import java.util.zip.GZIPInputStream

/**
 * The golden-vector check of rule T1k (vectors from tools/golden_vectors.py), shared by the JVM unit test and the
 * app's on-device self-test. On the phone the same Kotlin runs on Android's ICU regex engine, which the JVM test
 * cannot exercise.
 */
object GoldenCheck {
    class Lang(val sp: SentencePiece, val srcVocab: Map<String, Int>, val tgtPieces: Map<Int, String>) {
        companion object {
            fun load(dir: File) = Lang(
                SentencePiece(File(dir, "model.SRC").readBytes()),
                Json.obj(File(dir, "dict.SRC.json").readText()).mapValues { (it.value as Long).toInt() },
                Json.obj(File(dir, "dict.TGT.json").readText()).entries.associate { (it.value as Long).toInt() to it.key },
            )
        }
    }

    class Result(
        val n: Int,
        val identical: Int,
        val byStage: Map<String, Int>,
        val postN: Int,
        val postIdentical: Int,
        val seconds: Double,
        val examples: List<String>,
    ) {
        fun toJson(extra: Map<String, String> = emptyMap()): String = buildString {
            append("{\n")
            append("  \"n\": $n,\n")
            append("  \"identical\": $identical,\n")
            append("  \"identical_frac\": ${identical.toDouble() / n},\n")
            append("  \"by_stage\": {")
            append(byStage.entries.joinToString(", ") { "\"${it.key}\": ${it.value}" })
            append("},\n")
            append("  \"post_n\": $postN,\n")
            append("  \"post_identical\": $postIdentical,\n")
            append("  \"post_identical_frac\": ${postIdentical.toDouble() / postN},\n")
            append("  \"seconds\": ${"%.2f".format(Locale.ROOT, seconds)}")
            for ((k, v) in extra) append(",\n  ${jsonString(k)}: ${jsonString(v)}")
            append("\n}\n")
        }
    }

    fun readGz(stream: InputStream): List<Map<String, Any?>> = readJsonl(GZIPInputStream(stream))

    /** Plain JSONL. The Android build un-gzips `.gz` assets, so the app gets the vectors in this form. */
    fun readJsonl(stream: InputStream): List<Map<String, Any?>> {
        val text = stream.use { it.readBytes().toString(Charsets.UTF_8) }
        return text.lineSequence().filter { it.isNotBlank() }.map { Json.obj(it) }.toList()
    }

    fun run(prep: List<Map<String, Any?>>, post: List<Map<String, Any?>>, langs: Map<String, Lang>): Result {
        val t0 = System.nanoTime()
        val counts = linkedMapOf("text" to 0, "placeholders" to 0, "pieces" to 0, "ids" to 0)
        var all = 0
        val shown = ArrayList<String>()
        for (r in prep) {
            val tgt = r["tgt"] as String
            val lang = langs.getValue(tgt)
            val p = TextProc.preprocess(r["input"] as String, tgt)
            val pieces = lang.sp.encodeAsPieces(p.text.split(" ", limit = 3)[2])
            val ids = TextProc.encode(p.text, lang.sp, lang.srcVocab).toList()
            @Suppress("UNCHECKED_CAST")
            val wantPh = (r["placeholders"] as Map<String, String>).entries.map { it.key to it.value }
            val ok = mapOf(
                "text" to (p.text == r["text"]),
                "placeholders" to (p.placeholders.entries.map { it.key to it.value } == wantPh),
                "pieces" to (pieces == r["pieces"]),
                "ids" to (ids == (r["ids"] as List<*>).map { (it as Long).toInt() }),
            )
            for ((k, v) in ok) if (v) counts[k] = counts.getValue(k) + 1
            if (ok.values.all { it }) {
                all++
            } else if (shown.size < 5) {
                shown += "[$tgt] ${r["input"]}\n  got:  ${p.text}\n  want: ${r["text"]}\n" +
                    "  pieces: ${pieces.take(12)}\n  want:   ${(r["pieces"] as List<*>).take(12)}"
            }
        }
        var postOk = 0
        for (r in post) {
            val tgt = r["tgt"] as String
            val placeholders = TextProc.preprocess(r["input"] as String, tgt).placeholders
            val ids = (r["out_ids"] as List<*>).map { (it as Long).toInt() }.toIntArray()
            val final = TextProc.postprocess(TextProc.decode(ids, langs.getValue(tgt).tgtPieces), tgt, placeholders)
            if (final == r["final"]) postOk++ else if (shown.size < 10) shown += "[post $tgt] got:  $final\n  want: ${r["final"]}"
        }
        return Result(prep.size, all, counts, post.size, postOk, (System.nanoTime() - t0) / 1e9, shown)
    }
}
