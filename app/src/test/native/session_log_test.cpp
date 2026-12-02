#include <string>

#include "core/session_log.h"
#include "test_harness.h"

using aimbuddy::SessionLog;

TEST(session_log_keeps_lines_in_order_with_their_time) {
    SessionLog log;
    log.add(3'723'004LL, 'I', "Detection pipeline started");   // 01:02:03.004 on 1 January 1970
    log.add(3'723'500LL, 'W', "The game is not answering\nthe finger");
    CHECK(log.text() == "01:02:03.004 I Detection pipeline started\n01:02:03.500 W The game is not answering the finger\n");
}

TEST(session_log_forgets_the_oldest_lines_when_full) {
    SessionLog log;
    for (int i = 0; i < SessionLog::kMaxLines + 5; ++i) {
        log.add(0, 'I', std::to_string(i).c_str());
    }
    const std::string text = log.text();
    CHECK(text.find("00:00:00.000 I 5\n") == 0);   // lines 0 to 4 are gone
    CHECK(text.find("I 2004\n") != std::string::npos);
    log.clear();
    CHECK(log.text().empty());
}

TEST(session_log_cuts_a_long_line) {
    SessionLog log;
    log.add(0, 'E', std::string(1000, 'x').c_str());
    CHECK(log.text().size() == std::string("00:00:00.000 E ").size() + SessionLog::kMaxLineLength + 1);
}
