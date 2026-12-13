package teluguasr.edge

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * Rule T1k: the Kotlin preprocessing and BPE reproduce the Python edge code on every golden vector
 * (tools/golden_vectors.py: 3,910 preprocessing vectors from the parity corpus, both target tags). Also checked,
 * report-only: the Kotlin postprocessing on the reference's own dev outputs (rule T2's data).
 *
 * Needs the model folders (model.SRC, dict.SRC.json, dict.TGT.json) under <repo>/models/edge. Writes
 * <repo>/runs/translation/parity/kotlin.json, which configs/translation.yaml reads.
 */
class GoldenVectorsTest {
    private val repo = File(System.getProperty("edge.repo") ?: "../..").canonicalFile

    private fun rows(name: String) = GoldenCheck.readGz(javaClass.getResourceAsStream("/golden/$name")!!)

    @Test
    fun goldenVectors() {
        val langs = TextProc.TGT_TAGS.keys.associateWith {
            GoldenCheck.Lang.load(File(repo, "models/edge/indictrans2-dist-te-$it"))
        }
        val r = GoldenCheck.run(rows("prep.jsonl.gz"), rows("post.jsonl.gz"), langs)
        r.examples.forEach { println(it) }
        val jvm = System.getProperty("java.vm.name") + " " + System.getProperty("java.version")
        val report = r.toJson(
            mapOf("runtime" to jvm, "vectors" to "android/core/src/test/resources/golden (tools/golden_vectors.py)"),
        )
        val out = File(repo, "runs/translation/parity/kotlin.json")
        out.parentFile.mkdirs()
        out.writeText(report)
        println(report)
        assertEquals(r.n, r.identical, "preprocessing/BPE vectors that differ")
        assertEquals(r.postN, r.postIdentical, "postprocessing vectors that differ")
    }
}
