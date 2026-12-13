package teluguasr.edge

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * One translation direction on ONNX Runtime, the Kotlin twin of src/telugu_asr/edge/mt.py. It reads a model folder
 * written by tools/export_mt.py (as copied into the bundle's mt-en/ or mt-hi/): encoder[.int8].onnx,
 * decoder[.int8].onnx, model.SRC, dict.SRC.json, dict.TGT.json and mt.json.
 *
 * The ONNX Runtime Java API is the same on the JVM (com.microsoft.onnxruntime:onnxruntime) and on Android
 * (onnxruntime-android); this module compiles against the former and the app ships the latter.
 */
class Translator(dir: File, val precision: String = "int8", threads: Int = 4) : AutoCloseable {
    val meta: Map<String, Any?> = Json.obj(File(dir, "mt.json").readText())
    val tgt: String = meta["tgt"] as String
    private val layers = (meta["layers"] as Long).toInt()
    private val heads = (meta["heads"] as Long).toInt()
    private val headDim = (meta["head_dim"] as Long).toInt()
    private val eos = (meta["eos_id"] as Long).toInt()
    private val start = (meta["decoder_start_id"] as Long).toInt()
    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
        setInterOpNumThreads(1)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }
    private val suffix = mapOf("fp32" to "", "int8" to ".int8").getValue(precision)
    private val encoder = env.createSession(File(dir, "encoder$suffix.onnx").path, opts)
    private val decoder = env.createSession(File(dir, "decoder$suffix.onnx").path, opts)
    val sp = SentencePiece(File(dir, "model.SRC").readBytes())
    val srcVocab: Map<String, Int> = Json.obj(File(dir, "dict.SRC.json").readText())
        .mapValues { (it.value as Long).toInt() }
    val tgtPieces: Map<Int, String> = Json.obj(File(dir, "dict.TGT.json").readText())
        .entries.associate { (it.value as Long).toInt() to it.key }

    /** Milliseconds and steps of the last [translate] call. */
    var timing: Map<String, Double> = emptyMap()
        private set

    fun sourceIds(text: String): kotlin.Pair<IntArray, Map<String, String>> {
        val prep = TextProc.preprocess(text, tgt)
        return TextProc.encode(prep.text, sp, srcVocab) to prep.placeholders
    }

    fun translate(text: String, beams: Int = 1, maxNewTokens: Int = 256): String {
        if (pyStrip(text).isEmpty()) {
            timing = emptyMap()
            return ""
        }
        val t0 = System.nanoTime()
        val (ids, placeholders) = sourceIds(text)
        val t1 = System.nanoTime()
        val out = generate(ids, beams, maxNewTokens)
        val t2 = System.nanoTime()
        val hyp = TextProc.postprocess(TextProc.decode(out, tgtPieces), tgt, placeholders)
        timing = timing + ("text_ms" to ((t1 - t0) + (System.nanoTime() - t2)) / 1e6)
        return hyp
    }

    /** Output ids without the decoder start token, ending with `</s>` unless the length limit was hit. */
    fun generate(ids: IntArray, beams: Int = 1, maxNewTokens: Int = 256): IntArray {
        val t0 = System.nanoTime()
        val s = ids.size
        val inputIds = OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(s) { ids[it].toLong() }), longArrayOf(1, s.toLong()))
        val mask1 = OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(s) { 1L }), longArrayOf(1, s.toLong()))
        val cross1: FloatArray
        encoder.run(mapOf("input_ids" to inputIds, "attention_mask" to mask1)).use { r ->
            cross1 = (r.get(0) as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
        }
        inputIds.close()
        mask1.close()
        val t1 = System.nanoTime()
        val model = OrtStepModel(beams, s, cross1)
        val out = model.use {
            if (beams == 1) Search.greedy(it, start, eos, maxNewTokens) else Search.beam(it, beams, start, eos, maxNewTokens)
        }
        val t2 = System.nanoTime()
        timing = mapOf("encoder_ms" to (t1 - t0) / 1e6, "decoder_ms" to (t2 - t1) / 1e6, "steps" to out.size.toDouble())
        return out
    }

    /** The decoder graph with its cache: past_kv [L, 2, B, H, T, D] in, present_kv with T + 1 out. */
    private inner class OrtStepModel(private val beams: Int, private val srcLen: Int, cross1: FloatArray) :
        StepModel, AutoCloseable {
        override val vocab = (meta["vocab_tgt"] as Long).toInt()
        private val mask: OnnxTensor
        private val cross: OnnxTensor
        private var past: OnnxTensor // the next step's past_kv
        private var pastOwner: AutoCloseable // what frees it: itself, or the decoder result it came from
        private var pastLen = 0

        init {
            mask = OnnxTensor.createTensor(
                env, LongBuffer.wrap(LongArray(beams * srcLen) { 1L }), longArrayOf(beams.toLong(), srcLen.toLong()),
            )
            // cross_kv [L, 2, 1, H, S, D] repeated along the batch axis to [L, 2, B, H, S, D]
            val block = heads * srcLen * headDim
            val rep = FloatArray(layers * 2 * beams * block)
            for (lk in 0 until layers * 2) {
                for (b in 0 until beams) System.arraycopy(cross1, lk * block, rep, (lk * beams + b) * block, block)
            }
            cross = OnnxTensor.createTensor(env, FloatBuffer.wrap(rep), shape(srcLen))
            past = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), shape(0))
            pastOwner = past
        }

        private fun shape(t: Int) =
            longArrayOf(layers.toLong(), 2, beams.toLong(), heads.toLong(), t.toLong(), headDim.toLong())

        override fun step(tokens: IntArray): FloatArray {
            val tok = OnnxTensor.createTensor(
                env, LongBuffer.wrap(LongArray(beams) { tokens[it].toLong() }), longArrayOf(beams.toLong(), 1),
            )
            val feed = mapOf("input_ids" to tok, "encoder_attention_mask" to mask, "cross_kv" to cross, "past_kv" to past)
            val result = decoder.run(feed)
            tok.close()
            val logits = (result.get("logits").get() as OnnxTensor).floatBuffer
                .let { b -> FloatArray(b.remaining()).also { b.get(it) } }
            // present_kv feeds the next step as it is (no copy); its result is freed when it is replaced
            pastOwner.close()
            past = result.get("present_kv").get() as OnnxTensor
            pastOwner = result
            pastLen++
            return logits
        }

        override fun reorder(order: IntArray) {
            if (order.indices.all { order[it] == it }) return
            val src = past.floatBuffer // a copy
            val dst = FloatBuffer.allocate(src.capacity())
            val block = heads * pastLen * headDim
            for (lk in 0 until layers * 2) {
                for (b in 0 until beams) {
                    val from = (lk * beams + order[b]) * block
                    src.limit(from + block).position(from)
                    dst.put(src)
                }
            }
            dst.flip()
            pastOwner.close()
            past = OnnxTensor.createTensor(env, dst, shape(pastLen))
            pastOwner = past
        }

        override fun close() {
            mask.close()
            cross.close()
            pastOwner.close()
        }
    }

    override fun close() {
        encoder.close()
        decoder.close()
        opts.close()
    }
}
