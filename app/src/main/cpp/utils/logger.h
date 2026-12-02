#ifndef ESP_LOGGER_H
#define ESP_LOGGER_H

#include <android/log.h>
#include "../settings.h"

/**
 * @file Logger.h
 * @brief Android logcat wrapper macros for consistent logging
 * 
 * Provides LOGD, LOGI, LOGW, LOGE macros that wrap __android_log_print.
 * Debug logs can be disabled in production via ENABLE_DEBUG_LOGGING.
 * Info, warning and error lines are also kept in the session log (core/session_log.h), whatever reaches logcat, so a
 * player can send them with a bug report.
 */

namespace aimbuddy {
/// Writes one line to the session log, and to logcat when `toLogcat` is set.
void writeLog(int priority, bool toLogcat, const char* format, ...) __attribute__((format(printf, 3, 4)));
}

// Debug log (can be disabled in production)
#if ENABLE_DEBUG_LOGGING
    #define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, Config::LOG_TAG, __VA_ARGS__)
#else
    #define LOGD(...) ((void)0)
#endif

#define LOGI(...) aimbuddy::writeLog(ANDROID_LOG_INFO, ENABLE_INFO_LOGGING, __VA_ARGS__)
#define LOGW(...) aimbuddy::writeLog(ANDROID_LOG_WARN, ENABLE_WARN_LOGGING, __VA_ARGS__)
#define LOGE(...) aimbuddy::writeLog(ANDROID_LOG_ERROR, ENABLE_ERROR_LOGGING, __VA_ARGS__)

// Profiling log (can be disabled)
#if ENABLE_PROFILING
    #define LOGP(...) __android_log_print(ANDROID_LOG_INFO, Config::LOG_TAG, __VA_ARGS__)
#else
    #define LOGP(...) ((void)0)
#endif

#endif // ESP_LOGGER_H
