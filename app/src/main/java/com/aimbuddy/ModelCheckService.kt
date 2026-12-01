package com.aimbuddy

import android.app.Service
import android.content.Intent
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import android.os.RemoteException
import android.util.Log

/**
 * Loads and runs a model the player is importing, in a process of its own (`:modelcheck` in the manifest). The native
 * code that does it can crash on a model it cannot handle, and here that ends this process, not the app (ModelCheck).
 */
class ModelCheckService : Service() {
    private lateinit var thread: HandlerThread
    private lateinit var messenger: Messenger

    override fun onCreate() {
        super.onCreate()
        // Loading and running a model takes a moment: it is done off this process's main thread.
        thread = HandlerThread("ModelCheck").also { it.start() }
        messenger = Messenger(Handler(thread.looper) { message -> check(message) })
    }

    override fun onBind(intent: Intent): IBinder = messenger.binder

    override fun onDestroy() {
        thread.quitSafely()
        super.onDestroy()
    }

    /** Answers one request: the size the model read, 0 when it could not be used. */
    private fun check(request: Message): Boolean {
        val data = request.data
        val model = data.getString(KEY_MODEL).orEmpty()
        val files = if (data.getBoolean(KEY_TFLITE)) {
            ModelFiles.Tflite(model)
        } else {
            ModelFiles.Ncnn(model, data.getString(KEY_WEIGHTS).orEmpty())
        }
        val size = NativeBridge.readModelInputSize(files, data.getInt(KEY_SIZE))
        try {
            request.replyTo?.send(Message.obtain(null, MSG_RESULT, size, 0))
        } catch (e: RemoteException) {
            Log.w(TAG, "The app went away before the check of a model could be answered", e)
        }
        return true
    }

    companion object {
        private const val TAG = "ModelCheckService"
        const val MSG_CHECK = 1
        const val MSG_RESULT = 2
        const val KEY_TFLITE = "tflite"
        const val KEY_MODEL = "model"
        const val KEY_WEIGHTS = "weights"
        const val KEY_SIZE = "size"
    }
}
