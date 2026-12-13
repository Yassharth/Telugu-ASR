package teluguasr.edge

import java.io.File
import kotlin.test.Test

/**
 * Report-only: the whole Kotlin MT (text processing, BPE, ONNX Runtime, search) against the Python runner, on the
 * same inputs and settings: the dev edge ASR transcripts, the frozen bundle's int8 models, te->en greedy and te->hi
 * beam 5 (configs/translate-te.pipeline.json). Python's outputs: runs/translation/dev/edge_{en,hi}.jsonl.
 *
 * Off by default (minutes of CPU): gradle :core:test -PmtParity=N (N sentences, 0 = all). Writes
 * runs/translation/parity/kotlin_mt.json.
 */
class MtParityTest {
    private val repo = File(System.getProperty("edge.repo") ?: "../..").canonicalFile
    private val limit = (System.getProperty("edge.mtParity") ?: "-1").toInt()

    private fun jsonl(f: File) = f.readLines().filter { it.isNotBlank() }.map { Json.obj(it) }

    @Test
    fun mtParity() {
        if (limit < 0) {
            println("skipped: pass -PmtParity=N to run")
            return
        }
        val bundle = File(repo, "models/edge/translate-te")
        val pipeline = Json.obj(File(bundle, "pipeline.json").readText())
        val inputs = jsonl(File(repo, "runs/translation/dev/edge_dev.jsonl")).associate { it["id"] as String to it["asr"] as String }
        val parts = ArrayList<String>()
        for (tgt in listOf("en", "hi")) {
            @Suppress("UNCHECKED_CAST")
            val cfg = (pipeline["mt"] as Map<String, Map<String, Any?>>).getValue(tgt)
            val beams = (cfg["beams"] as Long).toInt()
            val python = jsonl(File(repo, "runs/translation/dev/edge_$tgt.jsonl"))
            val rows = if (limit == 0) python else python.take(limit)
            var same = 0
            var ms = 0.0
            val diffs = ArrayList<String>()
            Translator(File(bundle, cfg["dir"] as String), cfg["precision"] as String, 4).use { tr ->
                for (r in rows) {
                    val src = inputs.getValue(r["id"] as String)
                    val t0 = System.nanoTime()
                    val hyp = tr.translate(src, beams)
                    ms += (System.nanoTime() - t0) / 1e6
                    if (hyp == r["hyp"]) same++ else if (diffs.size < 5) diffs += "${r["id"]}\n  kt: $hyp\n  py: ${r["hyp"]}"
                }
            }
            println("$tgt beams=$beams: $same / ${rows.size} identical, ${"%.0f".format(ms / rows.size)} ms/sentence")
            diffs.forEach { println(it) }
            parts += "\"$tgt\": {\"beams\": $beams, \"n\": ${rows.size}, \"identical\": $same, " +
                "\"identical_frac\": ${same.toDouble() / rows.size}, \"ms_per_sentence\": ${"%.1f".format(java.util.Locale.ROOT, ms / rows.size)}}"
        }
        val out = File(repo, "runs/translation/parity/kotlin_mt.json")
        out.writeText("{\n  ${parts.joinToString(",\n  ")},\n  \"onnxruntime\": \"java\", \"threads\": 4\n}\n")
        println(out.readText())
    }
}
