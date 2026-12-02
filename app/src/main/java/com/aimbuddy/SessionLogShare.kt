package com.aimbuddy

import android.content.Context
import android.content.Intent
import android.os.Build
import androidx.core.content.FileProvider
import java.io.File

/**
 * Hands the session log to an app the player picks, to send with a bug report.
 *
 * The file holds the app's version, the phone, the settings and the lines AimBuddy and its touch helper logged since
 * AimBuddy started (see core/session_log.h). It is written to the app's cache, where only the picked app is let in.
 */
object SessionLogShare {

    /** The file's text: what it was recorded on, the settings, then the log, oldest line first. */
    fun text(): String {
        val log = NativeBridge.sessionLog().toString(Charsets.UTF_8)
        val processor = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) ", ${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else ""
        return buildString {
            appendLine("AimBuddy ${BuildConfig.AIMBUDDY_VERSION} (${BuildConfig.APPLICATION_ID})")
            appendLine("Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT}), ${Build.MANUFACTURER} ${Build.MODEL}$processor")
            appendLine()
            appendLine("Settings:")
            appendLine(NativeBridge.settingsSnapshot().trim())
            appendLine()
            appendLine("Log (times in UTC):")
            append(log.ifEmpty { "Nothing logged yet. Start AimBuddy, let the problem happen, then share the log again.\n" })
        }
    }

    /** Writes the file and opens the share sheet for it. */
    fun share(context: Context) {
        val folder = File(context.cacheDir, LOG_FOLDER).apply { mkdirs() }
        val file = File(folder, LOG_FILE)
        file.writeText(text())
        val uri = FileProvider.getUriForFile(context, "${context.packageName}$AUTHORITY_SUFFIX", file)
        val send = Intent(Intent.ACTION_SEND)
            .setType("text/plain")
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        context.startActivity(Intent.createChooser(send, context.getString(R.string.about_share_log)))
    }

    /** Must match the provider and file_paths.xml in the manifest. */
    private const val AUTHORITY_SUFFIX = ".logs"
    private const val LOG_FOLDER = "logs"
    private const val LOG_FILE = "aimbuddy-log.txt"
}
