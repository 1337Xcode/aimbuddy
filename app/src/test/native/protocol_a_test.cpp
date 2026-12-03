#include <vector>

#include "core/protocol_a.h"
#include "test_harness.h"

using namespace aimbuddy::touch;
using namespace aimbuddy::touch::evdev;

namespace {

/// Takes the merged screen's events and keeps nothing: these tests read what the multiplexer believes instead.
class Discard : public EventSink {
public:
    void emit(uint16_t, uint16_t, int32_t) override {}
};

TouchDeviceInfo protocolADevice() {
    TouchDeviceInfo info;
    info.slotCount = 16;
    info.axis(kAbsMtPositionX) = {true, 0, 1079};
    info.axis(kAbsMtPositionY) = {true, 0, 2399};
    info.axis(kAbsMtTrackingId) = {true, 0, kMaxContactId};
    info.axis(kAbsMtPressure) = {true, 0, 255};
    return info;
}

/// A protocol A screen as Huawei's driver writes it: each finger's values and id, then SYN_MT_REPORT; then the
/// touch button and the report.
struct Screen {
    explicit Screen(bool trackingIds = true) : converter(16, trackingIds), mux(protocolADevice(), &sink) {}

    struct Touch {
        int id;
        int x;
        int y;
    };

    void report(const std::vector<Touch>& touches, bool withIds = true) {
        for (const Touch& touch : touches) {
            send(kEvAbs, kAbsMtPressure, 60);
            send(kEvAbs, kAbsMtPositionX, touch.x);
            send(kEvAbs, kAbsMtPositionY, touch.y);
            if (withIds) {
                send(kEvAbs, kAbsMtTrackingId, touch.id);
            }
            send(kEvSyn, ProtocolAConverter::kSynMtReport, 0);
        }
        if (touches.empty()) {
            send(kEvSyn, ProtocolAConverter::kSynMtReport, 0);   // the driver's sync for a finger that lifted
        }
        send(kEvKey, kBtnTouch, touches.empty() ? 0 : 1);
        send(kEvSyn, kSynReport, 0);
    }

    void send(uint16_t type, uint16_t code, int32_t value) { converter.onEvent(type, code, value, &mux); }

    std::vector<TouchMux::RealContact> contacts() const {
        TouchMux::RealContact found[kMaxRealSlots];
        const int count = mux.copyRealContacts(found, kMaxRealSlots);
        return std::vector<TouchMux::RealContact>(found, found + count);
    }

    Discard sink;
    ProtocolAConverter converter;
    TouchMux mux;
};

}  // namespace

TEST(protocol_a_finger_goes_down_moves_and_lifts) {
    Screen screen;
    screen.report({{0, 500, 1200}});
    CHECK(screen.contacts().size() == 1);
    CHECK(screen.contacts()[0].x == 500 && screen.contacts()[0].y == 1200);
    screen.report({{0, 520, 1180}});
    CHECK(screen.contacts().size() == 1 && screen.contacts()[0].x == 520 && screen.contacts()[0].y == 1180);
    screen.report({});
    CHECK(screen.contacts().empty());
}

TEST(protocol_a_keeps_each_finger_in_its_slot_when_another_lifts) {
    Screen screen;
    screen.report({{0, 100, 2000}, {1, 900, 600}});    // the thumb on the stick, a finger turning the camera
    const std::vector<TouchMux::RealContact> both = screen.contacts();
    CHECK(both.size() == 2);
    screen.report({{1, 950, 620}});                     // the thumb lifts; the other finger moves on
    const std::vector<TouchMux::RealContact> one = screen.contacts();
    CHECK(one.size() == 1);
    CHECK(one[0].x == 950 && one[0].y == 620);
    CHECK(one[0].trackingId == both[1].trackingId);     // the same finger, not a new touch
    screen.report({{1, 950, 620}, {0, 110, 1990}});     // the thumb comes back: a new touch with a new id
    const std::vector<TouchMux::RealContact> again = screen.contacts();
    CHECK(again.size() == 2);
    CHECK(again[0].trackingId != both[0].trackingId);
}

TEST(protocol_a_puts_things_right_after_lost_events) {
    Screen screen;
    screen.report({{0, 100, 2000}, {1, 900, 600}});
    screen.send(kEvAbs, kAbsMtPositionX, 300);
    screen.send(kEvSyn, kSynDropped, 0);                // the kernel lost the rest of this report
    screen.send(kEvAbs, kAbsMtPositionY, 5);
    screen.send(kEvSyn, kSynReport, 0);
    CHECK(screen.contacts().size() == 2);               // nothing changed from a cut report
    screen.report({{1, 905, 610}});                     // the next one is whole
    CHECK(screen.contacts().size() == 1 && screen.contacts()[0].x == 905);
    CHECK(!screen.mux.needsResync());
}

TEST(protocol_a_without_ids_numbers_fingers_by_their_place_in_the_report) {
    Screen screen(false);
    screen.report({{0, 100, 2000}, {0, 900, 600}}, false);
    CHECK(screen.contacts().size() == 2);
    screen.report({{0, 120, 1990}, {0, 910, 590}}, false);
    CHECK(screen.contacts().size() == 2 && screen.contacts()[1].x == 910);
    screen.report({}, false);
    CHECK(screen.contacts().empty());
}

TEST(protocol_a_snapshot_lists_the_fingers_down) {
    Screen screen;
    screen.report({{3, 400, 800}});
    const ContactSnapshot snapshot = screen.converter.snapshot();
    int down = 0;
    for (const ContactSnapshot::Slot& slot : snapshot.slots) {
        if (slot.trackingId >= 0) {
            ++down;
            CHECK(slot.values[axisIndex(kAbsMtPositionX)] == 400 && slot.values[axisIndex(kAbsMtPositionY)] == 800);
        }
    }
    CHECK(down == 1);
}
