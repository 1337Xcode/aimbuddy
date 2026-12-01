package com.aimbuddy

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

/**
 * A graphics driver that crashes the app while the model is tried on the GPU must not crash it again at every start,
 * and nothing but such a crash may keep the GPU off.
 */
class GpuTrialTest {

    @get:Rule
    val folder = TemporaryFolder()

    private val version = 9

    /** The mark native code leaves while it tries the GPU, left at `leftAtMs`. */
    private fun leaveMark(leftAtMs: Long) {
        val mark = GpuTrial.markFile(folder.root)
        mark.writeText("trying the GPU\n")
        assertTrue(mark.setLastModified(leftAtMs))
    }

    @Test
    fun theGpuIsTriedOnAFirstRun() {
        assertTrue(GpuTrial.mayTryGpu(folder.root, version, emptyList()))
    }

    @Test
    fun aCrashDuringTheTrialKeepsTheGpuOffForThisVersion() {
        leaveMark(1_000_000)
        assertFalse(GpuTrial.mayTryGpu(folder.root, version, listOf(1_005_000)))
        assertFalse(GpuTrial.markFile(folder.root).exists())
        // The next starts leave no mark and see no new crash, and the GPU stays off.
        assertFalse(GpuTrial.mayTryGpu(folder.root, version, listOf(1_005_000)))
        assertFalse(GpuTrial.mayTryGpu(folder.root, version, emptyList()))
    }

    @Test
    fun anUpdateTriesTheGpuAgain() {
        leaveMark(1_000_000)
        assertFalse(GpuTrial.mayTryGpu(folder.root, version, listOf(1_005_000)))
        assertTrue(GpuTrial.mayTryGpu(folder.root, version + 1, emptyList()))
        assertTrue(GpuTrial.mayTryGpu(folder.root, version + 1, emptyList()))
    }

    @Test
    fun aMarkLeftWithoutACrashDoesNotTurnTheGpuOff() {
        // The process ended some other way (the player closed it, Android ended it): the mark is no proof.
        leaveMark(1_000_000)
        assertTrue(GpuTrial.mayTryGpu(folder.root, version, emptyList()))
        assertFalse(GpuTrial.markFile(folder.root).exists())
    }

    @Test
    fun aCrashBeforeTheTrialBeganIsNotBlamedOnTheGpu() {
        leaveMark(1_000_000)
        assertTrue(GpuTrial.mayTryGpu(folder.root, version, listOf(400_000, 999_000)))
    }

    @Test
    fun theOffMarkNamesTheVersionItHoldsFor() {
        leaveMark(1_000_000)
        GpuTrial.mayTryGpu(folder.root, version, listOf(2_000_000))
        assertEquals(version.toString(), File(folder.root, "gpu_off").readText().trim())
    }
}
