package com.aimbuddy

import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import kotlin.math.roundToInt

/**
 * Screen capture: a mirror of the display that renders into an image reader, whose frames are
 * handed to the native detector as they arrive.
 *
 * It owns the MediaProjection it is given and ends it in [stop]. If the system or the player ends
 * the projection (the "stop sharing" chip, a lock screen), `onEnded` is called so the rest of the
 * app can shut down with it.
 */
class CaptureSession(
    private val projection: MediaProjection,
    private val densityDpi: Int,
    private val onEnded: () -> Unit,
) {
    private val thread = HandlerThread("aimbuddy-capture").also { it.start() }
    private val handler = Handler(thread.looper)
    private var reader: ImageReader? = null
    private var display: VirtualDisplay? = null
    private var stopped = false

    /** Size of the images produced now. */
    var imageSize: Pair<Int, Int> = 0 to 0
        private set

    private val callback = object : MediaProjection.Callback() {
        override fun onStop() {
            Log.w(TAG, "The screen capture was ended by the system or the player")
            if (!stopped) {
                onEnded()
            }
        }
    }

    init {
        // Android 14 and later require the callback to be registered before the mirror is created.
        projection.registerCallback(callback, Handler(Looper.getMainLooper()))
    }

    /**
     * Starts mirroring a display of the given size. Returns the size of the images produced: the
     * display's shape, shrunk so its long edge is at most [MAX_LONG_EDGE].
     */
    fun start(displayWidth: Int, displayHeight: Int): Pair<Int, Int> {
        val (width, height) = captureSize(displayWidth, displayHeight)
        val newReader = createReader(width, height)
        reader = newReader
        display = projection.createVirtualDisplay(
            "AimBuddyCapture", width, height, densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            newReader.surface, null, null
        )
        imageSize = width to height
        Log.i(TAG, "Capturing at ${width}x$height")
        return imageSize
    }

    /** Changes the size of the mirror after the display changed shape. Returns the new image size. */
    fun resize(displayWidth: Int, displayHeight: Int): Pair<Int, Int> {
        val (width, height) = captureSize(displayWidth, displayHeight)
        val mirror = display ?: return imageSize
        val newReader = createReader(width, height)
        val oldReader = reader
        mirror.resize(width, height, densityDpi)
        mirror.surface = newReader.surface
        reader = newReader
        closeReader(oldReader)
        imageSize = width to height
        Log.i(TAG, "Capture resized to ${width}x$height")
        return imageSize
    }

    /** Ends the capture and releases everything. Safe to call more than once. */
    fun stop() {
        if (stopped) {
            return
        }
        stopped = true
        runCatching { display?.release() }
        display = null
        closeReader(reader)
        reader = null
        runCatching { projection.unregisterCallback(callback) }
        runCatching { projection.stop() }
        thread.quitSafely()   // lets the queued close run first
        Log.i(TAG, "Capture stopped")
    }

    /**
     * Closes a reader on the capture thread, where its frames are handled. Closed from any other
     * thread it could be closed while a frame from it is in use, and that frame would then fail
     * ("Image is already closed") and take the app down whenever the display changed shape.
     */
    private fun closeReader(old: ImageReader?) {
        old ?: return
        old.setOnImageAvailableListener(null, null)
        handler.post { runCatching { old.close() } }
    }

    /** A reader of the given size whose frames go to the native detector as they arrive. */
    private fun createReader(width: Int, height: Int): ImageReader =
        ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, MAX_IMAGES).apply {
            setOnImageAvailableListener({ source -> handleFrame(source) }, handler)
        }

    /** Passes the newest frame of `source` to the native detector. A frame that arrives as its reader closes is dropped. */
    private fun handleFrame(source: ImageReader) {
        try {
            val image = source.acquireLatestImage() ?: return
            try {
                // A frame soon after the last one passed on is handed back untouched: see MIN_FRAME_GAP_NS.
                if (image.timestamp - lastPassedNs in 0 until MIN_FRAME_GAP_NS) {
                    return
                }
                lastPassedNs = image.timestamp
                // Native code copies the detector's region before returning, so the buffer
                // can be handed straight back to the compositor afterwards.
                val buffer = image.hardwareBuffer
                if (buffer != null) {
                    try {
                        NativeBridge.onFrame(buffer, image.timestamp)
                    } finally {
                        buffer.close()
                    }
                }
            } finally {
                image.close()
            }
        } catch (e: IllegalStateException) {
            Log.d(TAG, "Dropped a frame from a reader that was closing: ${e.message}")
        }
    }

    /** Image size with the display's shape and a long edge of at most [MAX_LONG_EDGE]; both sides even. */
    private fun captureSize(displayWidth: Int, displayHeight: Int): Pair<Int, Int> {
        val scale = minOf(1f, MAX_LONG_EDGE.toFloat() / maxOf(displayWidth, displayHeight))
        val width = (displayWidth * scale).roundToInt() and 1.inv()
        val height = (displayHeight * scale).roundToInt() and 1.inv()
        return width to height
    }

    /** Capture time of the last frame passed to the detector, on the images' clock. Capture thread only. */
    private var lastPassedNs = Long.MIN_VALUE / 2

    private companion object {
        const val TAG = "CaptureSession"

        // The mirror delivers a frame at every refresh of the display, 120 or 165 a second on some phones, and each
        // frame passed on is locked (which waits for the GPU), copied and looked at for camera movement, competing
        // with the game. Detection runs at most about 60 times a second, so frames closer together than this, about
        // 70 a second, are handed back at once.
        const val MIN_FRAME_GAP_NS = 14_000_000L

        // The detector looks at a region of at most 448 px, so a wider capture only costs the
        // phone GPU time without helping detection.
        const val MAX_LONG_EDGE = 1600

        // Two images are enough: each one is copied and closed inside the callback.
        const val MAX_IMAGES = 2
    }
}
