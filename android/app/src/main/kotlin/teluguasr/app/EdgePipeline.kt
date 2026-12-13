package teluguasr.app

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineNemoEncDecCtcModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import teluguasr.edge.Json
import teluguasr.edge.Translator
import teluguasr.edge.jsonString
import teluguasr.edge.pyStrip
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.Locale

const val SAMPLE_RATE = 16000

/** One VAD segment and what the pipeline made of it. */
class Segment(val startS: Double, val endS: Double) {
    var te = ""
    val out = LinkedHashMap<String, String>()
    val ms = LinkedHashMap<String, Double>()
}

/**
 * The edge pipeline on Android, the Kotlin twin of src/telugu_asr/edge/pipeline.py: Silero VAD and IndicConformer
 * CTC through sherpa-onnx, then IndicTrans2 te->en and te->hi through teluguasr.edge.Translator. Everything is
 * configured by the bundle's frozen pipeline.json, as the Python runner is.
 */
class EdgePipeline(val root: File, threads: Int? = null, verify: Boolean = false, progress: (String) -> Unit = {}) :
    AutoCloseable {
    val cfg: Map<String, Any?> = Json.obj(File(root, "pipeline.json").readText())
    val threads: Int = threads ?: (cfg["threads"] as Long).toInt()
    private val vadConfig: VadModelConfig
    private val vadWindow: Int
    private val recognizer: OfflineRecognizer
    val mt = LinkedHashMap<String, Translator>()
    val beams = LinkedHashMap<String, Int>()

    init {
        if (verify) {
            @Suppress("UNCHECKED_CAST")
            val files = cfg["files"] as Map<String, String>
            val bad = files.entries.filterIndexed { i, (path, hash) ->
                progress("Checking ${i + 1}/${files.size}: $path")
                sha256(File(root, path)) != hash
            }.map { it.key }
            require(bad.isEmpty()) { "files differ from pipeline.json: $bad" }
        }
        @Suppress("UNCHECKED_CAST")
        val v = cfg["vad"] as Map<String, Any?>
        vadWindow = (v["window"] as Long).toInt()
        vadConfig = VadModelConfig(
            sileroVadModelConfig = SileroVadModelConfig(
                model = File(root, v["model"] as String).path,
                threshold = (v["threshold"] as Number).toFloat(),
                minSilenceDuration = (v["min_silence_s"] as Number).toFloat(),
                minSpeechDuration = (v["min_speech_s"] as Number).toFloat(),
                windowSize = vadWindow,
                maxSpeechDuration = (v["max_speech_s"] as Number).toFloat(),
            ),
            sampleRate = SAMPLE_RATE,
            numThreads = 1,
        )
        @Suppress("UNCHECKED_CAST")
        val a = cfg["asr"] as Map<String, Any?>
        val asrDir = File(root, a["dir"] as String)
        progress("Loading ASR")
        recognizer = OfflineRecognizer(
            null,
            OfflineRecognizerConfig( // as sherpa_onnx.OfflineRecognizer.from_nemo_ctc in the Python runner
                featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
                modelConfig = OfflineModelConfig(
                    nemo = OfflineNemoEncDecCtcModelConfig(model = File(asrDir, a["model"] as String).path),
                    tokens = File(asrDir, "tokens.txt").path,
                    numThreads = this.threads,
                    modelType = "nemo_ctc",
                ),
                decodingMethod = "greedy_search",
            ),
        )
        @Suppress("UNCHECKED_CAST")
        for ((tgt, m) in cfg["mt"] as Map<String, Map<String, Any?>>) {
            progress("Loading MT te->$tgt")
            mt[tgt] = Translator(File(root, m["dir"] as String), m["precision"] as String, this.threads)
            beams[tgt] = (m["beams"] as Long).toInt()
        }
    }

    fun newVad() = Vad(null, vadConfig)

    fun asr(samples: FloatArray): String {
        val s = recognizer.createStream()
        try {
            s.acceptWaveform(samples, SAMPLE_RATE)
            recognizer.decode(s)
            return pyStrip(recognizer.getResult(s).text)
        } finally {
            s.release()
        }
    }

    fun translate(te: String, seg: Segment) {
        for ((tgt, tr) in mt) {
            val t0 = System.nanoTime()
            seg.out[tgt] = tr.translate(te, beams.getValue(tgt))
            seg.ms["mt_$tgt"] = (System.nanoTime() - t0) / 1e6
        }
    }

    fun segment(start: Long, samples: FloatArray): Segment {
        val seg = Segment(start.toDouble() / SAMPLE_RATE, (start + samples.size).toDouble() / SAMPLE_RATE)
        val t0 = System.nanoTime()
        seg.te = asr(samples)
        seg.ms["asr"] = (System.nanoTime() - t0) / 1e6
        translate(seg.te, seg)
        return seg
    }

    /** VAD window by window, as a live stream would, then ASR + MT per segment. Returns them and the VAD ms. */
    fun process(audio: FloatArray): Pair<List<Segment>, Double> {
        val vad = newVad()
        val segs = ArrayList<Segment>()
        var vadMs = 0.0
        var t = System.nanoTime()
        fun drain() {
            while (!vad.empty()) {
                val f = vad.front()
                vad.pop()
                vadMs += (System.nanoTime() - t) / 1e6
                segs.add(segment(f.start, f.samples))
                t = System.nanoTime()
            }
        }
        var i = 0
        while (i < audio.size) {
            vad.acceptWaveform(audio.copyOfRange(i, minOf(i + vadWindow, audio.size)))
            drain()
            i += vadWindow
        }
        vad.flush()
        drain()
        vadMs += (System.nanoTime() - t) / 1e6
        vad.release()
        return segs to vadMs
    }

    override fun close() {
        mt.values.forEach { it.close() }
        recognizer.release()
    }

    companion object {
        fun sha256(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            f.inputStream().use { s ->
                val buf = ByteArray(1 shl 20)
                while (true) {
                    val n = s.read(buf)
                    if (n < 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }

        /** Peak resident memory of this process (VmHWM), as ru_maxrss in the Python runner on Linux. */
        fun peakRssMb(): Double {
            val line = File("/proc/self/status").readLines().first { it.startsWith("VmHWM:") }
            return line.split(Regex("\\s+"))[1].toDouble() / 1024.0
        }

        /** 16 kHz WAV, PCM16 or float32, channels averaged (soundfile + mean in the Python runner). */
        fun readWav(f: File): FloatArray {
            RandomAccessFile(f, "r").use { raf ->
                val bytes = ByteArray(raf.length().toInt())
                raf.readFully(bytes)
                val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                require(String(bytes, 0, 4) == "RIFF" && String(bytes, 8, 4) == "WAVE") { "$f: not a WAV file" }
                var pos = 12
                var format = 0
                var channels = 0
                var rate = 0
                var bits = 0
                while (pos + 8 <= bytes.size) {
                    val id = String(bytes, pos, 4)
                    val size = b.getInt(pos + 4)
                    val body = pos + 8
                    if (id == "fmt ") {
                        format = b.getShort(body).toInt() and 0xFFFF
                        channels = b.getShort(body + 2).toInt()
                        rate = b.getInt(body + 4)
                        bits = b.getShort(body + 14).toInt()
                        if (format == 0xFFFE) format = b.getShort(body + 24).toInt() and 0xFFFF // extensible
                    } else if (id == "data") {
                        require(rate == SAMPLE_RATE) { "$f: $rate Hz; the pipeline takes $SAMPLE_RATE Hz" }
                        val frames = size / (channels * bits / 8)
                        val out = FloatArray(frames)
                        for (k in 0 until frames) {
                            var acc = 0.0
                            for (c in 0 until channels) {
                                val o = body + (k * channels + c) * bits / 8
                                acc += when {
                                    format == 3 && bits == 32 -> b.getFloat(o).toDouble()
                                    format == 1 && bits == 16 -> b.getShort(o) / 32768.0
                                    else -> error("$f: WAV format $format/$bits bits not supported")
                                }
                            }
                            out[k] = (acc / channels).toFloat()
                        }
                        return out
                    }
                    pos = body + size + (size and 1)
                }
                error("$f: no data chunk")
            }
        }

        /** NumPy's default (linear) percentile. */
        fun percentile(xs: List<Double>, q: Double): Double {
            if (xs.isEmpty()) return 0.0
            val s = xs.sorted()
            val pos = (s.size - 1) * q / 100.0
            val lo = kotlin.math.floor(pos).toInt()
            val hi = kotlin.math.ceil(pos).toInt()
            return s[lo] + (s[hi] - s[lo]) * (pos - lo)
        }
    }
}

/**
 * The benchmark of rules T8 and T9, as `edge_translate.py bench`: the bundle's bench/ clips (FLEURS dev), the VAD run
 * as a live stream would, per-stage compute, the real-time factor of VAD + ASR + both MT directions, latency from the
 * end of a segment to both translations, and peak resident memory. Writes the same JSON keys as the Python runner.
 */
object Bench {
    fun run(root: File, device: String, out: File, limit: Int? = null, progress: (String) -> Unit): String {
        val t0 = System.nanoTime()
        val pipe = EdgePipeline(root, verify = true, progress = progress)
        val loadS = (System.nanoTime() - t0) / 1e9
        val bench = File(root, "bench")
        val all = File(bench, "manifest.jsonl").readLines().filter { it.isNotBlank() }.map { Json.obj(it) }
        val rows = if (limit != null) all.take(limit) else all
        var audioS = 0.0
        val stage = linkedMapOf("vad" to 0.0, "asr" to 0.0)
        for (t in pipe.mt.keys) stage["mt_$t"] = 0.0
        val latency = ArrayList<Double>()
        var nSeg = 0
        for ((k, r) in rows.withIndex()) {
            progress("Clip ${k + 1}/${rows.size}")
            val audio = EdgePipeline.readWav(File(bench, (r["audio_filepath"] as String).removePrefix("BENCH/")))
            audioS += audio.size.toDouble() / SAMPLE_RATE
            val (segs, vadMs) = pipe.process(audio)
            stage["vad"] = stage.getValue("vad") + vadMs / 1000
            for (s in segs) {
                nSeg++
                for ((key, v) in s.ms) stage[key] = stage.getValue(key) + v / 1000
                latency.add(s.ms.values.sum())
            }
        }
        val total = stage.values.sum()
        val peak = EdgePipeline.peakRssMb()
        pipe.close()
        val f = { x: Double -> "%.6f".format(Locale.ROOT, x) }
        val json = buildString {
            append("{\n")
            append("  \"device\": ${jsonString(device)},\n")
            append("  \"platform\": ${jsonString("Android ${android.os.Build.VERSION.RELEASE} (API ${android.os.Build.VERSION.SDK_INT}) ${android.os.Build.SUPPORTED_ABIS.firstOrNull()}")},\n")
            append("  \"soc\": ${jsonString(if (android.os.Build.VERSION.SDK_INT >= 31) "${android.os.Build.SOC_MANUFACTURER} ${android.os.Build.SOC_MODEL}" else android.os.Build.HARDWARE)},\n")
            append("  \"runtime\": \"Kotlin app: sherpa-onnx 2.0.4 (static, ORT 1.28.2) for VAD + ASR, onnxruntime-android 1.23.2 for MT\",\n")
            append("  \"bundle\": ${jsonString(pipe.cfg["name"] as String)},\n")
            append("  \"threads\": ${pipe.threads},\n")
            append("  \"clips\": ${rows.size},\n")
            append("  \"segments\": $nSeg,\n")
            append("  \"audio_s\": ${"%.2f".format(Locale.ROOT, audioS)},\n")
            append("  \"load_s\": ${"%.2f".format(Locale.ROOT, loadS)},\n")
            append("  \"compute_s\": {${stage.entries.joinToString(", ") { "\"${it.key}\": ${f(it.value)}" }}},\n")
            append("  \"rtf\": {${stage.entries.joinToString(", ") { "\"${it.key}\": ${f(it.value / audioS)}" }}, \"total\": ${f(total / audioS)}},\n")
            append("  \"latency_ms\": {\"p50\": ${f(EdgePipeline.percentile(latency, 50.0))}, \"p90\": ${f(EdgePipeline.percentile(latency, 90.0))}, \"max\": ${f(latency.maxOrNull() ?: 0.0)}},\n")
            append("  \"peak_rss_mb\": ${"%.1f".format(Locale.ROOT, peak)}\n")
            append("}\n")
        }
        out.writeText(json)
        return json
    }
}
