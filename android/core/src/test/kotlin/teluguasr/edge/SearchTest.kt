package teluguasr.edge

import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The decoding loops on a toy decoder: the same cases as tests/test_edge_mt.py for the Python runner. */
class SearchTest {
    private val eos = 2
    private val a = 3
    private val b = 4

    /** Next-token probabilities that depend only on the token fed in; other tokens get logit -30. */
    private class Toy(private val dist: Map<Int, Map<Int, Double>>) : StepModel {
        override val vocab = 5
        override fun step(tokens: IntArray): FloatArray {
            val out = FloatArray(tokens.size * vocab) { -30f }
            for ((i, t) in tokens.withIndex()) {
                for ((tok, p) in dist[t].orEmpty()) out[i * vocab + tok] = ln(p).toFloat()
            }
            return out
        }

        override fun reorder(order: IntArray) {}
    }

    @Test
    fun beamFindsTheBetterSequenceGreedyMisses() {
        // greedy: A (0.6) then </s> (0.4): log(0.24)/2 = -0.71; beam: B (0.4) then </s> (0.95): log(0.38)/2 = -0.48
        val toy = Toy(
            mapOf(
                eos to mapOf(a to 0.6, b to 0.4),
                a to mapOf(eos to 0.4, a to 0.3, b to 0.3),
                b to mapOf(eos to 0.95, a to 0.025, b to 0.025),
            ),
        )
        assertContentEquals(intArrayOf(a, eos), Search.greedy(toy, eos, eos, 10))
        assertContentEquals(intArrayOf(b, eos), Search.beam(toy, 2, eos, eos, 10))
    }

    @Test
    fun lengthLimitWithoutEos() {
        val loop = mapOf(a to 0.9, b to 0.1)
        val toy = Toy(mapOf(eos to loop, a to loop, b to loop))
        assertContentEquals(intArrayOf(a, a, a, a), Search.greedy(toy, eos, eos, 4)) // no </s> at the limit
        assertContentEquals(intArrayOf(a, a, a, a), Search.beam(toy, 3, eos, eos, 4))
    }

    @Test
    fun finishedKeepsTheBestNAndBreaksTiesLikeTransformers() {
        val f = Search.Finished(2)
        f.add(intArrayOf(1), -2.0, 2) // -1.0
        f.add(intArrayOf(2), -1.0, 2) // -0.5
        f.add(intArrayOf(3), -3.0, 2) // -1.5: worse than both, not kept
        assertEquals(listOf(1, 2), f.hyps.map { it.second[0] }.sorted())
        f.add(intArrayOf(4), -1.0, 2) // -0.5 again: replaces the worst; the tie goes to the later hypothesis
        assertContentEquals(intArrayOf(4), f.best())
        assertFalse(Search.Finished(2).isDone(-0.1, 5)) // fewer than n finished: never done
        assertTrue(f.isDone(-3.0, 6)) // -3.0 / 5 = -0.6 <= worst -0.5
        assertFalse(f.isDone(-2.4, 6)) // -2.4 / 5 = -0.48
    }

    @Test
    fun topKOrdersByValueThenIndex() {
        val x = floatArrayOf(0.1f, 0.5f, 0.3f, 0.5f, -1f, 0.9f)
        assertContentEquals(intArrayOf(5, 1, 3, 2), Search.topK(x, 4))
    }
}
