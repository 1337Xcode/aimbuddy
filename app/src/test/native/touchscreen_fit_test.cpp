#include <string>

#include "core/touchscreen_fit.h"
#include "test_harness.h"

using namespace aimbuddy::touch;

namespace {

// A phone's touchscreen: direct, with a touch button and slots.
DeviceTraits phoneScreen() {
    DeviceTraits traits;
    traits.direct = true;
    traits.touchButton = true;
    traits.slots = true;
    traits.positions = true;
    traits.trackingId = true;
    return traits;
}

}  // namespace

TEST(a_phone_touchscreen_is_a_likely_fit) {
    CHECK(classifyTouchscreen(phoneScreen()) == TouchscreenFit::kLikely);
}

TEST(a_multi_touch_device_without_the_direct_flag_is_a_possible_fit) {
    DeviceTraits traits = phoneScreen();
    traits.direct = false;
    CHECK(classifyTouchscreen(traits) == TouchscreenFit::kPossible);
}

TEST(the_emulator_screen_without_a_touch_button_is_a_possible_fit) {
    DeviceTraits traits = phoneScreen();
    traits.direct = false;
    traits.touchButton = false;
    CHECK(classifyTouchscreen(traits) == TouchscreenFit::kPossible);
}

TEST(a_touchpad_is_never_a_fit) {
    DeviceTraits traits = phoneScreen();
    traits.pointer = true;
    CHECK(classifyTouchscreen(traits) == TouchscreenFit::kNone);
}

TEST(a_device_without_positions_or_with_slots_but_no_ids_is_not_a_fit) {
    DeviceTraits noPositions = phoneScreen();
    noPositions.positions = false;
    CHECK(classifyTouchscreen(noPositions) == TouchscreenFit::kNone);
    DeviceTraits noTrackingId = phoneScreen();
    noTrackingId.trackingId = false;
    CHECK(classifyTouchscreen(noTrackingId) == TouchscreenFit::kNone);
}

TEST(a_protocol_a_screen_is_a_fit) {
    // Huawei's and Honor's touchscreens: positions and ids, but no slots
    DeviceTraits protocolA = phoneScreen();
    protocolA.slots = false;
    CHECK(classifyTouchscreen(protocolA) == TouchscreenFit::kLikely);
    protocolA.trackingId = false;   // a driver that does not number its fingers either
    CHECK(classifyTouchscreen(protocolA) == TouchscreenFit::kLikely);
    protocolA.direct = false;       // an accessibility wrapper that copies the screen without being one
    CHECK(classifyTouchscreen(protocolA) == TouchscreenFit::kPossible);
}

TEST(the_reason_a_device_is_refused_is_named) {
    CHECK(whyNotATouchscreen(phoneScreen()) == nullptr);
    DeviceTraits touchpad = phoneScreen();
    touchpad.pointer = true;
    CHECK(std::string(whyNotATouchscreen(touchpad)) == "a touchpad that moves a pointer");
    DeviceTraits keys;
    CHECK(std::string(whyNotATouchscreen(keys)) == "reports no touch positions");
    DeviceTraits slotsWithoutIds = phoneScreen();
    slotsWithoutIds.trackingId = false;
    CHECK(std::string(whyNotATouchscreen(slotsWithoutIds)) == "numbers its contacts but gives them no ids");
    // Every device the classification refuses has a reason.
    CHECK(classifyTouchscreen(slotsWithoutIds) == TouchscreenFit::kNone);
}
