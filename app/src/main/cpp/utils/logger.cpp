#include "logger.h"

#include <cstdarg>
#include <cstdio>
#include <ctime>

#include "../core/session_log.h"

namespace aimbuddy {

namespace {

/// The letter logcat shows for a priority.
char levelLetter(int priority) {
    switch (priority) {
        case ANDROID_LOG_ERROR:
            return 'E';
        case ANDROID_LOG_WARN:
            return 'W';
        default:
            return 'I';
    }
}

int64_t unixNowMs() {
    timespec now{};
    clock_gettime(CLOCK_REALTIME, &now);
    return static_cast<int64_t>(now.tv_sec) * 1000 + now.tv_nsec / 1'000'000;
}

}  // namespace

void writeLog(int priority, bool toLogcat, const char* format, ...) {
    char line[512];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);
    if (toLogcat) {
        __android_log_write(priority, Config::LOG_TAG, line);
    }
    sessionLog().add(unixNowMs(), levelLetter(priority), line);
}

}  // namespace aimbuddy
