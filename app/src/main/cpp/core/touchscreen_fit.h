#ifndef AIMBUDDY_CORE_TOUCHSCREEN_FIT_H
#define AIMBUDDY_CORE_TOUCHSCREEN_FIT_H

namespace aimbuddy::touch {

/// What an input device says about itself, as far as telling a touchscreen from everything else.
struct DeviceTraits {
    bool direct = false;       ///< INPUT_PROP_DIRECT: the contacts are on the display itself.
    bool pointer = false;      ///< INPUT_PROP_POINTER: a touchpad that moves a cursor.
    bool touchButton = false;  ///< Has BTN_TOUCH.
    bool slots = false;        ///< Numbers its contacts in slots (ABS_MT_SLOT, protocol B).
    bool positions = false;    ///< Reports ABS_MT_POSITION_X and ABS_MT_POSITION_Y.
    bool trackingId = false;   ///< Reports ABS_MT_TRACKING_ID.
};

/// How well a device matches a phone's touchscreen.
enum class TouchscreenFit {
    kNone,      ///< Not a touchscreen the multiplexer can copy.
    kPossible,  ///< Multi-touch, but it does not announce itself as a direct touchscreen (some drivers, emulators).
    kLikely,    ///< A direct multi-touch device with a touch button, which is what phones have.
};

/**
 * Judges a device from what it reports. A touchpad never counts. A screen without slots speaks the old protocol A
 * (Huawei's and Honor's drivers do), which ProtocolAConverter reads; one with slots must give its contacts ids.
 */
inline TouchscreenFit classifyTouchscreen(const DeviceTraits& traits) {
    if (!traits.positions || traits.pointer || (traits.slots && !traits.trackingId)) {
        return TouchscreenFit::kNone;
    }
    return traits.direct && traits.touchButton ? TouchscreenFit::kLikely : TouchscreenFit::kPossible;
}

/**
 * Why a device is no touchscreen the multiplexer can copy, in words for the player who reads the touch test; null
 * when it is one. Read in the order classifyTouchscreen checks.
 */
inline const char* whyNotATouchscreen(const DeviceTraits& traits) {
    if (traits.pointer) {
        return "a touchpad that moves a pointer";
    }
    if (!traits.positions) {
        return "reports no touch positions";
    }
    if (traits.slots && !traits.trackingId) {
        return "numbers its contacts but gives them no ids";
    }
    return nullptr;
}

}  // namespace aimbuddy::touch

#endif  // AIMBUDDY_CORE_TOUCHSCREEN_FIT_H
