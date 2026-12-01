package com.aimbuddy

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.util.Log
import java.io.File

/**
 * Keeps the GPU out of detection on a phone whose graphics driver crashed the app while the model was tried on it.
 *
 * A driver that crashes takes the whole process with it, so nothing in the app can catch it. Native code leaves a
 * mark on disk while it tries the GPU and takes it away once the GPU has proved itself, was not chosen, or the run
 * ended (DetectionPipeline::setGpuTrial). A mark still there at the next start, with Android's record of a crash
 * after it was left, means the GPU crashed the app: the GPU stays off for this version of the app, and is tried
 * again after an update, which may carry the fix.
 */
object GpuTrial {
    private const val TAG = "GpuTrial"
    private const val MARK_FILE = "gpu_trial"
    private const val OFF_FILE = "gpu_off"
    /** Exit records read to find the crash: the service's process may not be the last one of the app to end. */
    private const val EXITS_READ = 8

    /** Where native code leaves its mark while it tries the GPU. */
    fun markFile(filesDir: File): File = File(filesDir, MARK_FILE)

    /**
     * Whether the model may be tried on the GPU in this run. `crashTimesMs` are the times of the app's recent
     * crashes, newest or oldest first. Reads and tidies the files the last run left in `filesDir`.
     */
    fun mayTryGpu(filesDir: File, versionCode: Int, crashTimesMs: List<Long>): Boolean {
        val mark = markFile(filesDir)
        val off = File(filesDir, OFF_FILE)
        if (mark.exists()) {
            val leftAtMs = mark.lastModified()
            if (crashTimesMs.any { it >= leftAtMs }) {
                off.writeText(versionCode.toString())
                Log.w(TAG, "The app crashed while trying the GPU: it stays off for this version")
            }
            mark.delete()
        }
        if (!off.exists()) {
            return true
        }
        if (off.readText().trim() == versionCode.toString()) {
            return false
        }
        off.delete()   // a newer version: worth another try
        return true
    }

    /** Times of the app's recent crashes, Java or native, as Android recorded them. */
    fun recentCrashTimesMs(context: Context): List<Long> {
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        return activityManager.getHistoricalProcessExitReasons(context.packageName, 0, EXITS_READ)
            .filter { it.reason == ApplicationExitInfo.REASON_CRASH_NATIVE || it.reason == ApplicationExitInfo.REASON_CRASH }
            .map { it.timestamp }
    }
}
