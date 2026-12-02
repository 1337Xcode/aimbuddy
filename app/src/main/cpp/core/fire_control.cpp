#include "fire_control.h"

#include <algorithm>
#include <cmath>

namespace aimbuddy {

FireOutput FireControl::step(int64_t nowNs, bool onTarget) {
    if (!settings_.enabled || !isArmed(nowNs, onTarget)) {
        tapsInBurst_ = 0;
        nextPressNs_ = 0;
        return lift();
    }
    if (settings_.mode == FireMode::kHold) {
        return down_ ? FireOutput() : press(nowNs);
    }
    return stepTapping(nowNs);
}

FireOutput FireControl::release() {
    onSinceNs_ = 0;
    tapsInBurst_ = 0;
    nextPressNs_ = 0;
    return lift();
}

/// True once the aim has stayed on a target for the hold time, and through a short loss of it after that.
bool FireControl::isArmed(int64_t nowNs, bool onTarget) {
    if (onTarget) {
        if (onSinceNs_ == 0) {
            onSinceNs_ = nowNs;
        }
        lastOnNs_ = nowNs;
    } else if (onSinceNs_ != 0 && nowNs - lastOnNs_ > kTargetGraceNs) {
        onSinceNs_ = 0;
    }
    return onSinceNs_ != 0 && nowNs - onSinceNs_ >= settings_.aimHoldNs;
}

/// Taps, or bursts of taps: each press lasts a short while, and the next starts a period after the last one did.
FireOutput FireControl::stepTapping(int64_t nowNs) {
    const int64_t period = tapPeriodNs_;
    if (down_) {
        const int64_t downNs = std::min(kTapDownNs, period / 2);
        if (nowNs - downSinceNs_ < downNs) {
            return FireOutput();
        }
        nextPressNs_ = downSinceNs_ + period;
        if (settings_.mode == FireMode::kBurst && ++tapsInBurst_ >= std::max(settings_.burstTaps, 1)) {
            tapsInBurst_ = 0;
            nextPressNs_ += kBurstRestNs;
        }
        return lift();
    }
    return nowNs >= nextPressNs_ ? press(nowNs) : FireOutput();
}

/// The time from one tap to the next, varied a little when asked.
int64_t FireControl::periodNs() {
    const float perSecond = std::clamp(settings_.tapsPerSecond, 1.0f, 20.0f);
    const float seconds = (1.0f / perSecond) * (1.0f + spread(kTimingVariation));
    return static_cast<int64_t>(seconds * 1e9f);
}

/// A random amount between -`amount` and `amount`, or 0 when variation is off.
float FireControl::spread(float amount) {
    if (!settings_.vary) {
        return 0.0f;
    }
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    return amount * unit(random_);
}

FireOutput FireControl::press(int64_t nowNs) {
    // a varied tap lands at a random place in a disc around the centre, evenly over its area
    const float reach = settings_.buttonRadiusPx * kPlaceVariation;
    const float angle = 3.14159265f * spread(1.0f);
    const float distance = reach * std::sqrt(std::fabs(spread(1.0f)));
    down_ = true;
    downSinceNs_ = nowNs;
    tapPeriodNs_ = periodNs();
    FireOutput output;
    output.action = FireAction::kDown;
    output.x = settings_.buttonX + distance * std::cos(angle);
    output.y = settings_.buttonY + distance * std::sin(angle);
    return output;
}

FireOutput FireControl::lift() {
    if (!down_) {
        return FireOutput();
    }
    down_ = false;
    FireOutput output;
    output.action = FireAction::kUp;
    return output;
}

}  // namespace aimbuddy
