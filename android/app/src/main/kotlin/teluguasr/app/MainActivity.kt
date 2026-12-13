package teluguasr.app

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import teluguasr.edge.GoldenCheck
import teluguasr.edge.TextProc
import teluguasr.edge.jsonString
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Two screens in one: Translate (microphone -> VAD segments -> Telugu text -> English and Hindi, with timings and a
 * speak button using the phone's own text-to-speech) and the measurement tools (benchmark for rules T8/T9, the
 * golden-vector self-test on Android's regex engine, and a dev eval to compare with the Python runner).
 *
 * The bundle is not in the APK: push it with
 *   adb push models/edge/translate-te /sdcard/Android/data/teluguasr.app/files/
 * Results are written next to it, to be fetched with adb pull.
 */
class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor() // loading, ASR + MT, benchmark: one at a time
    private var pipeline: EdgePipeline? = null
    private var tts: TextToSpeech? = null
    private val recording = AtomicBoolean(false)
    private lateinit var status: TextView
    private lateinit var output: LinearLayout
    private lateinit var recordButton: Button
    private val files by lazy { getExternalFilesDir(null)!! }
    private val bundle by lazy { File(files, "translate-te") }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val pad = (12 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(pad, pad, pad, pad) }
        status = TextView(this).apply { textSize = 14f }
        root.addView(status)
        val row1 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val row2 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row1.addView(button("Load") { load() })
        recordButton = button("Record") { toggleRecording() }
        row1.addView(recordButton)
        row1.addView(button("Clear") { output.removeAllViews() })
        row2.addView(button("Benchmark") { benchmark() })
        row2.addView(button("Self-test") { selfTest() })
        row2.addView(button("Eval dev") { evalDev() })
        root.addView(row1)
        root.addView(row2)
        output = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root.addView(ScrollView(this).apply { addView(output) }, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        tts = TextToSpeech(this) {}
        setStatus(
            if (File(bundle, "pipeline.json").exists()) "Bundle found: ${bundle.path}\nTap Load (checks every file's sha256 first)."
            else "No bundle at ${bundle.path}\nPush it with:\nadb push models/edge/translate-te /sdcard/Android/data/teluguasr.app/files/",
        )
    }

    private fun button(label: String, onClick: () -> Unit) =
        Button(this).apply { text = label; isAllCaps = false; setOnClickListener { onClick() } }

    private fun setStatus(s: String) = runOnUiThread { status.text = s }

    private fun note(s: String) = runOnUiThread {
        output.addView(TextView(this).apply { text = s; typeface = Typeface.MONOSPACE; textSize = 12f }, 0)
    }

    private fun background(name: String, block: () -> Unit) {
        worker.execute {
            try {
                block()
            } catch (e: Throwable) {
                setStatus("$name failed: ${e.message}")
                note(e.stackTraceToString().take(2000))
            }
        }
    }

    private fun load(then: (() -> Unit)? = null) {
        if (pipeline != null) {
            then?.invoke()
            return
        }
        background("Loading") {
            val t0 = System.nanoTime()
            pipeline = EdgePipeline(bundle, verify = true) { setStatus(it) }
            val s = (System.nanoTime() - t0) / 1e9
            val p = pipeline!!
            setStatus(
                "${p.cfg["name"]} loaded in ${"%.1f".format(s)} s, ${p.threads} threads, " +
                    "peak memory ${"%.0f".format(EdgePipeline.peakRssMb())} MB\n" +
                    p.mt.keys.joinToString(", ") { "te->$it beams ${p.beams[it]}" },
            )
            then?.let { runOnUiThread(it) }
        }
    }

    // ------------------------------------------------------------------------------------------- translate
    private fun toggleRecording() {
        if (recording.get()) {
            recording.set(false)
            recordButton.text = "Record"
            return
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
            return
        }
        load {
            recording.set(true)
            recordButton.text = "Stop"
            Thread { recordLoop() }.start()
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, results)
        if (results.firstOrNull() == PackageManager.PERMISSION_GRANTED) toggleRecording()
    }

    @Suppress("MissingPermission") // checked in toggleRecording
    private fun recordLoop() {
        val p = pipeline ?: return
        val minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT, maxOf(minBuf, SAMPLE_RATE * 4),
        )
        val vad = p.newVad()
        val window = FloatArray(512)
        var heard = 0L
        rec.startRecording()
        setStatus("Listening. Speak Telugu; a segment ends after 1 s of silence.")
        fun drain() {
            while (!vad.empty()) {
                val seg = vad.front()
                vad.pop()
                val samples = seg.samples
                val start = seg.start
                worker.execute { show(p.segment(start, samples)) }
            }
        }
        while (recording.get()) {
            val n = rec.read(window, 0, window.size, AudioRecord.READ_BLOCKING)
            if (n <= 0) continue
            vad.acceptWaveform(if (n == window.size) window.copyOf() else window.copyOf(n))
            heard += n
            drain()
        }
        rec.stop()
        rec.release()
        vad.flush()
        drain()
        vad.release()
        setStatus("Stopped after ${"%.1f".format(heard.toDouble() / SAMPLE_RATE)} s of audio.")
    }

    private fun show(seg: Segment) = runOnUiThread {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(0, 16, 0, 16) }
        val ms = seg.ms.entries.joinToString("  ") { "${it.key} ${"%.0f".format(it.value)}" }
        box.addView(TextView(this).apply { text = "[%.2f-%.2f s]  %s ms".format(seg.startS, seg.endS, ms); textSize = 11f })
        box.addView(TextView(this).apply { text = seg.te; textSize = 18f })
        for ((tgt, text) in seg.out) {
            val line = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            line.addView(TextView(this).apply { this.text = text; textSize = 16f }, LinearLayout.LayoutParams(0, -2, 1f))
            line.addView(button("Speak ${tgt.uppercase()}") { speak(text, tgt) })
            box.addView(line)
        }
        output.addView(box, 0)
    }

    private fun speak(text: String, tgt: String) {
        val t = tts ?: return
        val locale = if (tgt == "hi") Locale("hi", "IN") else Locale("en", "IN")
        if (t.setLanguage(locale) < 0) {
            setStatus("No ${locale.displayName} voice installed (Settings > Text-to-speech).")
            return
        }
        t.speak(text, TextToSpeech.QUEUE_FLUSH, null, "seg")
    }

    // ------------------------------------------------------------------------------------------ measuring
    private fun benchmark() {
        if (pipeline != null) {
            setStatus("Restart the app before benchmarking, so peak memory and load time are measured from cold.")
            return
        }
        note("Benchmark started (311 FLEURS dev clips, 54 min of audio). Keep the app in front.")
        background("Benchmark") {
            val device = "${Build.MANUFACTURER} ${Build.MODEL}"
            val out = File(files, "bench_android.json")
            val json = Bench.run(bundle, device, out) { setStatus("Benchmark: $it") }
            note(json)
            setStatus("Benchmark written to ${out.path}\nadb pull ${out.path} runs/translation/devices/")
        }
    }

    private fun selfTest() {
        background("Self-test") {
            setStatus("Self-test: golden vectors (rule T1k) on Android's regex engine")
            val langs = TextProc.TGT_TAGS.keys.associateWith { GoldenCheck.Lang.load(File(bundle, "mt-$it")) }
            // The build stores golden/*.jsonl.gz un-gzipped, as golden/*.jsonl; accept either.
            fun vectors(name: String) = if ("$name.jsonl" in assets.list("golden").orEmpty()) {
                GoldenCheck.readJsonl(assets.open("golden/$name.jsonl"))
            } else {
                GoldenCheck.readGz(assets.open("golden/$name.jsonl.gz"))
            }
            val r = GoldenCheck.run(vectors("prep"), vectors("post"), langs)
            val out = File(files, "selftest_android.json")
            out.writeText(r.toJson(mapOf("runtime" to "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT}) ${Build.MANUFACTURER} ${Build.MODEL}")))
            r.examples.forEach { note(it) }
            note(out.readText())
            setStatus("Self-test: ${r.identical}/${r.n} preprocessing, ${r.postIdentical}/${r.postN} postprocessing identical -> ${out.path}")
        }
    }

    /** One clip = one segment, as `edge_translate.py eval`; compare with runs/translation/dev/edge_dev.jsonl. */
    private fun evalDev() {
        load {
            background("Eval") {
                val p = pipeline!!
                val bench = File(bundle, "bench")
                val rows = File(bench, "manifest.jsonl").readLines().filter { it.isNotBlank() }
                    .map { teluguasr.edge.Json.obj(it) }
                val out = File(files, "eval_android.jsonl")
                out.bufferedWriter().use { w ->
                    for ((k, r) in rows.withIndex()) {
                        setStatus("Eval: clip ${k + 1}/${rows.size}")
                        val audio = EdgePipeline.readWav(File(bench, (r["audio_filepath"] as String).removePrefix("BENCH/")))
                        val seg = p.segment(0, audio)
                        val hyps = seg.out.entries.joinToString(", ") { "\"hyp_${it.key}\": ${jsonString(it.value)}" }
                        val ms = seg.ms.entries.joinToString(", ") { "\"${it.key}\": ${"%.1f".format(Locale.ROOT, it.value)}" }
                        w.write("{\"id\": ${jsonString(r["id"] as String)}, \"asr\": ${jsonString(seg.te)}, $hyps, \"ms\": {$ms}}\n")
                    }
                }
                setStatus("Eval written to ${out.path}\nadb pull ${out.path} runs/translation/devices/")
            }
        }
    }

    override fun onDestroy() {
        recording.set(false)
        worker.shutdown()
        tts?.shutdown()
        pipeline?.close()
        super.onDestroy()
    }
}
