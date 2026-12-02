#include "session_log.h"

#include <cstdio>
#include <cstring>

namespace aimbuddy {

namespace {

constexpr int64_t kMsPerDay = 24LL * 60 * 60 * 1000;

}  // namespace

void SessionLog::add(int64_t unixMs, char level, const char* text) {
    std::lock_guard<std::mutex> lock(mutex_);
    Line& line = lines_[next_];
    line.unixMs = unixMs;
    line.level = level;
    std::snprintf(line.text, sizeof(line.text), "%s", text != nullptr ? text : "");
    // a line keeps to one line, so the export reads one entry per line
    for (char* c = line.text; *c != '\0'; ++c) {
        if (*c == '\n' || *c == '\r') {
            *c = ' ';
        }
    }
    next_ = (next_ + 1) % kMaxLines;
    if (count_ < kMaxLines) {
        ++count_;
    }
}

std::string SessionLog::text() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string out;
    out.reserve(static_cast<size_t>(count_) * 80);
    const int first = (next_ - count_ + kMaxLines) % kMaxLines;
    for (int i = 0; i < count_; ++i) {
        const Line& line = lines_[(first + i) % kMaxLines];
        const int64_t inDay = ((line.unixMs % kMsPerDay) + kMsPerDay) % kMsPerDay;
        char stamp[32];
        std::snprintf(stamp, sizeof(stamp), "%02d:%02d:%02d.%03d %c ", static_cast<int>(inDay / 3'600'000),
                      static_cast<int>(inDay / 60'000 % 60), static_cast<int>(inDay / 1000 % 60),
                      static_cast<int>(inDay % 1000), line.level);
        out += stamp;
        out += line.text;
        out += '\n';
    }
    return out;
}

void SessionLog::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    next_ = 0;
    count_ = 0;
}

SessionLog& sessionLog() {
    static SessionLog log;
    return log;
}

}  // namespace aimbuddy
