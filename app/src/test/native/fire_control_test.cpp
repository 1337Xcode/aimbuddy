#include <cmath>
#include <vector>

#include "core/fire_control.h"
#include "test_harness.h"

using aimbuddy::FireAction;
using aimbuddy::FireControl;
using aimbuddy::FireMode;
using aimbuddy::FireOutput;
using aimbuddy::FireSettings;

namespace {

constexpr int64_t kMs = 1'000'000;
constexpr int64_t kStepNs = 8 * kMs;   // the aim loop's pace

FireSettings settingsFor(FireMode mode) {
    FireSettings settings;
    settings.enabled = true;
    settings.mode = mode;
    settings.buttonX = 2000.0f;
    settings.buttonY = 800.0f;
    settings.buttonRadiusPx = 60.0f;
    settings.tapsPerSecond = 8.0f;
    settings.burstTaps = 3;
    settings.aimHoldNs = 60 * kMs;
    settings.vary = false;
    return settings;
}

/// One press or lift and when it came.
struct Event {
    int64_t atNs;
    FireOutput output;
};

/// Steps the controller from `fromNs` to `toNs` with the aim on the target or off it, keeping every press and lift.
void run(FireControl& fire, int64_t fromNs, int64_t toNs, bool onTarget, std::vector<Event>* events) {
    for (int64_t t = fromNs; t < toNs; t += kStepNs) {
        const FireOutput output = fire.step(t, onTarget);
        if (output.action != FireAction::kNone) {
            events->push_back({t, output});
        }
    }
}

int countPresses(const std::vector<Event>& events) {
    int presses = 0;
    for (const Event& event : events) {
        presses += event.output.action == FireAction::kDown ? 1 : 0;
    }
    return presses;
}

}  // namespace

TEST(fire_waits_for_the_aim_to_stay_on_the_target) {
    FireControl fire;
    fire.setSettings(settingsFor(FireMode::kTap));
    std::vector<Event> events;
    run(fire, 0, 56 * kMs, true, &events);
    CHECK(events.empty());
    run(fire, 56 * kMs, 80 * kMs, true, &events);
    CHECK(!events.empty() && events[0].output.action == FireAction::kDown && events[0].atNs >= 60 * kMs);
    CHECK(events[0].output.x == 2000.0f && events[0].output.y == 800.0f);   // no variation asked for: the centre
}

TEST(fire_taps_at_the_chosen_rate) {
    FireControl fire;
    fire.setSettings(settingsFor(FireMode::kTap));
    std::vector<Event> events;
    run(fire, 0, 60 * kMs + 1000 * kMs, true, &events);
    CHECK(countPresses(events) == 8);   // 8 a second for one second after the hold
    // every tap is a press then a lift 40 ms later, and the presses are 125 ms apart
    for (size_t i = 0; i + 1 < events.size(); i += 2) {
        CHECK(events[i].output.action == FireAction::kDown && events[i + 1].output.action == FireAction::kUp);
        CHECK(events[i + 1].atNs - events[i].atNs == 40 * kMs);
        if (i >= 2) {
            CHECK(events[i].atNs - events[i - 2].atNs == 128 * kMs || events[i].atNs - events[i - 2].atNs == 120 * kMs);
        }
    }
}

TEST(fire_bursts_then_rests) {
    FireControl fire;
    fire.setSettings(settingsFor(FireMode::kBurst));
    std::vector<Event> events;
    run(fire, 0, 60 * kMs + 1000 * kMs, true, &events);
    std::vector<int64_t> presses;
    for (const Event& event : events) {
        if (event.output.action == FireAction::kDown) {
            presses.push_back(event.atNs);
        }
    }
    CHECK(presses.size() >= 6);
    CHECK(presses[1] - presses[0] < 140 * kMs && presses[2] - presses[1] < 140 * kMs);   // three quick taps
    CHECK(presses[3] - presses[2] >= 125 * kMs + FireControl::kBurstRestNs);              // then the rest
}

TEST(fire_holds_through_a_short_loss_and_lifts_after_a_long_one) {
    FireControl fire;
    fire.setSettings(settingsFor(FireMode::kHold));
    std::vector<Event> events;
    run(fire, 0, 200 * kMs, true, &events);
    CHECK(countPresses(events) == 1 && fire.isDown());
    run(fire, 200 * kMs, 264 * kMs, false, &events);   // a box missed for 64 ms
    run(fire, 264 * kMs, 400 * kMs, true, &events);
    CHECK(events.size() == 1 && fire.isDown());          // no lift, no second press
    run(fire, 400 * kMs, 520 * kMs, false, &events);    // gone
    CHECK(events.size() == 2 && events[1].output.action == FireAction::kUp && events[1].atNs <= 400 * kMs + 112 * kMs);
}

TEST(fire_lifts_when_switched_off_or_released) {
    FireControl fire;
    FireSettings settings = settingsFor(FireMode::kHold);
    fire.setSettings(settings);
    std::vector<Event> events;
    run(fire, 0, 200 * kMs, true, &events);
    CHECK(fire.isDown());
    settings.enabled = false;
    fire.setSettings(settings);
    CHECK(fire.step(200 * kMs, true).action == FireAction::kUp);
    settings.enabled = true;
    fire.setSettings(settings);
    run(fire, 208 * kMs, 400 * kMs, true, &events);
    CHECK(fire.isDown());
    CHECK(fire.release().action == FireAction::kUp);
    CHECK(fire.release().action == FireAction::kNone);
    CHECK(fire.step(408 * kMs, true).action == FireAction::kNone);   // released: the hold time starts over
}

TEST(fire_varies_taps_inside_the_button_and_around_the_rate) {
    FireControl fire(42);
    FireSettings settings = settingsFor(FireMode::kTap);
    settings.vary = true;
    fire.setSettings(settings);
    std::vector<Event> events;
    run(fire, 0, 60 * kMs + 10'000 * kMs, true, &events);
    const float reach = settings.buttonRadiusPx * FireControl::kPlaceVariation;
    bool someOffCentre = false;
    int64_t shortest = 1'000'000 * kMs;
    int64_t longest = 0;
    int64_t lastPress = -1;
    for (const Event& event : events) {
        if (event.output.action != FireAction::kDown) {
            continue;
        }
        const float distance = std::hypot(event.output.x - settings.buttonX, event.output.y - settings.buttonY);
        CHECK(distance <= reach + 0.01f);
        someOffCentre = someOffCentre || distance > 1.0f;
        if (lastPress >= 0) {
            shortest = std::min(shortest, event.atNs - lastPress);
            longest = std::max(longest, event.atNs - lastPress);
        }
        lastPress = event.atNs;
    }
    CHECK(someOffCentre);
    CHECK(shortest >= 104 * kMs);   // 125 ms less 15%, to the next 8 ms step
    CHECK(longest <= 152 * kMs);    // 125 ms and 15%, to the next 8 ms step
    CHECK(longest - shortest >= 16 * kMs);
}

TEST(fire_zone_is_the_upper_half_of_the_body) {
    // a box 60 px wide and 160 px tall around (1000, 500): its top is at 420
    CHECK(aimbuddy::isInFireZone(1000.0f, 500.0f, 60.0f, 160.0f, 1000.0f, 430.0f));    // the head
    CHECK(aimbuddy::isInFireZone(1000.0f, 500.0f, 60.0f, 160.0f, 1025.0f, 495.0f));    // the chest, near the edge
    CHECK(!aimbuddy::isInFireZone(1000.0f, 500.0f, 60.0f, 160.0f, 1000.0f, 540.0f));   // the legs
    CHECK(!aimbuddy::isInFireZone(1000.0f, 500.0f, 60.0f, 160.0f, 1000.0f, 410.0f));   // above the head
    CHECK(!aimbuddy::isInFireZone(1000.0f, 500.0f, 60.0f, 160.0f, 1040.0f, 450.0f));   // beside it
}
