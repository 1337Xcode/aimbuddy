package com.aimbuddy

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.os.RemoteException
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.coroutines.resume

/**
 * Finds out whether a model the player picked can be used, and the picture size it reads, without risking the app.
 *
 * Each try runs in ModelCheckService's own process. An NCNN model says nothing of its size, and ncnn does not check
 * that a network made with fixed shapes is given the size it was made for: given another, it reads past its buffers
 * and the process dies. Here only the check's process dies, which says "not this size", and the next size is tried.
 */
object ModelCheck {
    private const val TAG = "ModelCheck"

    /** Sizes tried for an NCNN model that does not state its own: the app's models' size, then the common exports. */
    val NCNN_SIZES = listOf(256, 320, 640, 416, 384, 512)

    /** Longest a single try may take: a large model on a slow phone loads and runs in a few seconds. */
    private const val TRY_TIMEOUT_MS = 60_000L

    /** The sizes to try, in order, for a model whose description states [declaredSize] (0 for none). */
    fun sizesToTry(files: ModelFiles, declaredSize: Int): List<Int> = when {
        files is ModelFiles.Tflite -> listOf(0)   // the model says its own size
        declaredSize > 0 -> listOf(declaredSize)
        else -> NCNN_SIZES
    }

    /** The picture size the model reads, or 0 when it cannot be used at any size tried. Call off the main thread. */
    suspend fun readInputSize(context: Context, files: ModelFiles, declaredSize: Int): Int {
        for (size in sizesToTry(files, declaredSize)) {
            val read = tryOnce(context, files, size)
            if (read > 0) {
                return read
            }
        }
        return 0
    }

    /** One try in the check's process: the size the model read, or 0 when it failed or took the process down. */
    private suspend fun tryOnce(context: Context, files: ModelFiles, size: Int): Int {
        val app = context.applicationContext
        return withTimeoutOrNull(TRY_TIMEOUT_MS) {
            withContext(Dispatchers.Main) { awaitCheck(app, files, size) }
        } ?: 0
    }

    /** Binds to the check, asks it once and waits for its answer. Runs on the main thread, as the binding's callbacks do. */
    private suspend fun awaitCheck(app: Context, files: ModelFiles, size: Int): Int =
            suspendCancellableCoroutine { continuation ->
                lateinit var connection: ServiceConnection
                var bound = true
                fun unbind() {
                    if (bound) {
                        bound = false
                        app.unbindService(connection)
                    }
                }
                fun finish(result: Int) {
                    unbind()
                    if (continuation.isActive) {
                        continuation.resume(result)
                    }
                }
                val replies = Messenger(Handler(Looper.getMainLooper()) { reply ->
                    finish(reply.arg1)
                    true
                })
                connection = object : ServiceConnection {
                    override fun onServiceConnected(name: ComponentName, service: IBinder) {
                        val request = Message.obtain(null, ModelCheckService.MSG_CHECK).apply {
                            data = requestOf(files, size)
                            replyTo = replies
                        }
                        try {
                            Messenger(service).send(request)
                        } catch (e: RemoteException) {
                            Log.w(TAG, "The model check went away before it was asked", e)
                            finish(0)
                        }
                    }

                    // The check's process died while it held the model: the model cannot be run at this size.
                    override fun onServiceDisconnected(name: ComponentName) = finish(0)
                    override fun onBindingDied(name: ComponentName) = finish(0)
                    override fun onNullBinding(name: ComponentName) = finish(0)
                }
                val intent = Intent(app, ModelCheckService::class.java)
                if (!app.bindService(intent, connection, Context.BIND_AUTO_CREATE)) {
                    Log.e(TAG, "The model check could not be started")
                    finish(0)
                    return@suspendCancellableCoroutine
                }
                continuation.invokeOnCancellation { Handler(Looper.getMainLooper()).post { unbind() } }
            }

    private fun requestOf(files: ModelFiles, size: Int) = Bundle().apply {
        putBoolean(ModelCheckService.KEY_TFLITE, files is ModelFiles.Tflite)
        putString(ModelCheckService.KEY_MODEL, files.modelPath)
        putString(ModelCheckService.KEY_WEIGHTS, files.weightsPath)
        putInt(ModelCheckService.KEY_SIZE, size)
    }
}
