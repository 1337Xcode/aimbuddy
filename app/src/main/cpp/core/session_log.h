#ifndef AIMBUDDY_CORE_SESSION_LOG_H
#define AIMBUDDY_CORE_SESSION_LOG_H

#include <array>
#include <cstdint>
#include <mutex>
#include <string>

namespace aimbuddy {

/**
 * The latest lines the app logged, kept in memory so a player can send them with a bug report.
 *
 * Release builds print almost nothing to logcat, so this is the one record of what the pipeline, the aim and the touch
 * helper did. It holds the newest kMaxLines lines, each cut to kMaxLineLength characters, and forgets the oldest.
 * Thread safe.
 */
class SessionLog {
public:
    static constexpr int kMaxLines = 2000;
    static constexpr int kMaxLineLength = 240;

    /// Adds a line: `unixMs` is when it was written (milliseconds since 1970, UTC), `level` a letter such as 'I' or 'W'.
    void add(int64_t unixMs, char level, const char* text);

    /// Every line kept, oldest first, one per line as "hh:mm:ss.mmm L text" in UTC.
    std::string text() const;

    void clear();

private:
    struct Line {
        int64_t unixMs = 0;
        char level = 'I';
        char text[kMaxLineLength + 1] = {};
    };

    mutable std::mutex mutex_;
    std::array<Line, kMaxLines> lines_{};
    int next_ = 0;    ///< Where the next line goes.
    int count_ = 0;   ///< Lines kept, up to kMaxLines.
};

/// The app's one record.
SessionLog& sessionLog();

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_SESSION_LOG_H
