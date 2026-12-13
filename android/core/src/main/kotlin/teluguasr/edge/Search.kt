package teluguasr.edge

import java.util.PriorityQueue
import kotlin.math.exp
import kotlin.math.ln

/**
 * One decoder step for a batch of beams. [step] feeds one token per beam and returns the logits, row-major
 * [beams x vocab]. [reorder] makes beam b continue from previous beam order[b] (the cache follows).
 */
interface StepModel {
    val vocab: Int
    fun step(tokens: IntArray): FloatArray
    fun reorder(order: IntArray)
}

/**
 * Greedy and beam search, ported from src/telugu_asr/edge/mt.py. The beam search follows transformers 4.46.3
 * with IndicTrans2's settings: log-softmax scores, the top 2 x beams candidates per step, an end-of-sentence
 * candidate kept only if it ranks within the top `beams`, length penalty 1.0 (score / generated length, the
 * end-of-sentence token counted), early_stopping False, and the live beams added to the finished ones at the end.
 *
 * Arithmetic: log-softmax in float32 with the sum accumulated in double; NumPy's float32 exp and pairwise sum differ
 * in the last bits, so a near-tie can rank differently from the Python runner. No rule depends on bit-exactness;
 * the JVM check reports agreement.
 */
object Search {
    fun greedy(model: StepModel, start: Int, eos: Int, maxNewTokens: Int): IntArray {
        val out = ArrayList<Int>()
        var tok = start
        repeat(maxNewTokens) {
            val logits = model.step(intArrayOf(tok))
            var best = 0
            for (v in 1 until model.vocab) if (logits[v] > logits[best]) best = v // first maximum, as argmax
            tok = best
            out.add(tok)
            if (tok == eos) return out.toIntArray()
        }
        return out.toIntArray()
    }

    /** transformers' BeamHypotheses (length_penalty 1.0, early_stopping False) for one sentence. */
    class Finished(private val beams: Int) {
        val hyps = ArrayList<kotlin.Pair<Double, IntArray>>()
        private var worst = 1e9

        fun add(tokens: IntArray, sumLogprobs: Double, generatedLen: Int) {
            val score = sumLogprobs / generatedLen
            if (hyps.size < beams || score > worst) {
                hyps.add(score to tokens)
                if (hyps.size > beams) {
                    val ranked = hyps.indices.sortedWith(compareBy<Int>({ hyps[it].first }, { it }))
                    hyps.removeAt(ranked[0])
                    worst = hyps.minOf { it.first }
                } else {
                    worst = minOf(score, worst)
                }
            }
        }

        fun isDone(bestSumLogprobs: Double, curLen: Int): Boolean {
            if (hyps.size < beams) return false
            return worst >= bestSumLogprobs / (curLen - 1)
        }

        /** The highest score; among equal scores the later one, as Python's sorted(...)[-1]. */
        fun best(): IntArray {
            var b = 0
            for (k in 1 until hyps.size) if (hyps[k].first >= hyps[b].first) b = k
            return hyps[b].second
        }
    }

    fun beam(model: StepModel, beams: Int, start: Int, eos: Int, maxNewTokens: Int): IntArray {
        val vocab = model.vocab
        var scores = FloatArray(beams) { if (it == 0) 0f else -1e9f }
        var seqs = List(beams) { IntArray(0) }
        var tokens = IntArray(beams) { start }
        val finished = Finished(beams)
        var curLen = 1 // counts the decoder start token, as in transformers
        var done = false
        val k = 2 * beams
        val cand = FloatArray(beams * vocab)
        while (true) {
            val logits = model.step(tokens)
            for (b in 0 until beams) logSoftmaxInto(logits, b * vocab, vocab, scores[b], cand)
            val top = topK(cand, k)
            val nxt = ArrayList<Triple<Float, Int, Int>>()
            for ((rank, flat) in top.withIndex()) {
                val b = flat / vocab
                val t = flat % vocab
                val s = cand[flat]
                if (t == eos) {
                    if (rank < beams) finished.add(seqs[b], s.toDouble(), curLen) // generated length counts </s>
                } else {
                    nxt.add(Triple(s, b, t))
                }
                if (nxt.size == beams) break
            }
            done = done || finished.isDone(cand[top[0]].toDouble(), curLen + 1)
            val order = IntArray(beams) { nxt[it].second }
            scores = FloatArray(beams) { nxt[it].first }
            seqs = List(beams) { seqs[nxt[it].second] + nxt[it].third }
            tokens = IntArray(beams) { nxt[it].third }
            model.reorder(order)
            curLen++
            if (done || curLen >= 1 + maxNewTokens) break
        }
        if (!done) for (b in 0 until beams) finished.add(seqs[b], scores[b].toDouble(), seqs[b].size)
        val best = finished.best()
        return if (best.size < maxNewTokens) best + eos else best
    }

    /** out[off + v] = log_softmax(logits[off ..])[v] + beamScore, in float32 like the Python runner. */
    internal fun logSoftmaxInto(logits: FloatArray, off: Int, n: Int, beamScore: Float, out: FloatArray) {
        var m = Float.NEGATIVE_INFINITY
        for (v in off until off + n) if (logits[v] > m) m = logits[v]
        var sum = 0.0
        for (v in off until off + n) sum += exp((logits[v] - m).toDouble())
        val lse = ln(sum).toFloat()
        for (v in off until off + n) out[v] = ((logits[v] - m) - lse) + beamScore
    }

    /** Indices of the k largest values, largest first; equal values by index. */
    internal fun topK(x: FloatArray, k: Int): IntArray {
        val heap = PriorityQueue<Int>(k + 1) { a, b ->
            val c = x[a].compareTo(x[b])
            if (c != 0) c else b.compareTo(a) // the smallest value (and among equals the largest index) on top
        }
        for (i in x.indices) {
            if (heap.size < k) {
                heap.add(i)
            } else {
                val h = heap.peek()
                if (x[i] > x[h] || (x[i] == x[h] && i < h)) {
                    heap.poll()
                    heap.add(i)
                }
            }
        }
        return heap.toList().sortedWith { a, b -> val c = x[b].compareTo(x[a]); if (c != 0) c else a.compareTo(b) }
            .toIntArray()
    }
}
