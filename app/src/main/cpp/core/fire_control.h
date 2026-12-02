#ifndef AIMBUDDY_CORE_FIRE_CONTROL_H
#define AIMBUDDY_CORE_FIRE_CONTROL_H

#include <cstdint>
#include <random>

namespace aimbuddy {

/// How the fire finger presses the game's fire button while the aim is on a target.
enum class FireMode : int {
    kHold = 0,    ///< Hold it down, for automatic weapons.
    kTap = 1,     ///< Tap it again and again, for weapons and games that fire once per press.
    kBurst = 2,   ///< Tap a few times, rest, and tap again.
};

/// The player's choices for the fire finger, with the button's place in display pixels.
struct FireSettings {
    bool enabled = false;
    FireMode mode = FireMode::kTap;
    float buttonX = 0.0f;            ///< Centre of the fire button, display pixels.
    float buttonY = 0.0f;
    float buttonRadiusPx = 60.0f;    ///< The button's size; a varied tap lands inside a third of it.
    float tapsPerSecond = 8.0f;      ///< How fast taps and bursts come.
    int burstTaps = 3;               ///< Taps in one burst.
    int64_t aimHoldNs = 60'000'000;  ///< The aim must stay on a target this long before the first press.
    bool vary = true;                ///< Vary each tap's timing and place a little, as a hand would.
};

/**
 * True when the crosshair is on the part of a target the fire finger shoots at: the upper half of its body box, from the
 * top to the centre, where the head and chest are. A box given as its centre and size, all in the same pixels.
 */
inline bool isInFireZone(float centerX, float centerY, float width, float height, float crosshairX, float crosshairY) {
    const float halfWidth = width * 0.5f;
    return crosshairX >= centerX - halfWidth && crosshairX <= centerX + halfWidth &&
           crosshairY >= centerY - height * 0.5f && crosshairY <= centerY;
}

/// What the fire finger should do now.
enum class FireAction : uint8_t {
    kNone,
    kDown,   ///< Press at (x, y).
    kUp,     ///< Lift.
};

struct FireOutput {
    FireAction action = FireAction::kNone;
    float x = 0.0f;
    float y = 0.0f;
};

/**
 * Decides when the fire finger presses and lifts.
 *
 * It is told each step whether the aim is on a target. Once it has been for FireSettings::aimHoldNs, the finger presses
 * in the chosen mode; it keeps going through a loss of the target shorter than kTargetGraceNs, so a box missed for one
 * frame does not break a burst, and lifts after that. It does no input or output, so it can be tested anywhere.
 */
class FireControl {
public:
    explicit FireControl(uint32_t seed = 1) : random_(seed) {}

    void setSettings(const FireSettings& settings) { settings_ = settings; }

    /// One step at `nowNs` (steady clock); `onTarget` says whether the aim is on a target now.
    FireOutput step(int64_t nowNs, bool onTarget);

    /// Lifts the finger at once if it is down and forgets the target, for when firing must stop whatever the settings say.
    FireOutput release();

    bool isDown() const { return down_; }

    /// A target lost for less than this keeps the fire going.
    static constexpr int64_t kTargetGraceNs = 100'000'000;
    /// The longest a tap holds the button down; faster taps hold it for half their period.
    static constexpr int64_t kTapDownNs = 40'000'000;
    /// The rest after a burst.
    static constexpr int64_t kBurstRestNs = 300'000'000;
    /// How far a varied tap's timing may stray, as a share of the period.
    static constexpr float kTimingVariation = 0.15f;
    /// How far from the centre a varied tap may land, as a share of the button's radius.
    static constexpr float kPlaceVariation = 0.3f;

private:
    bool isArmed(int64_t nowNs, bool onTarget);
    FireOutput press(int64_t nowNs);
    FireOutput lift();
    FireOutput stepTapping(int64_t nowNs);
    int64_t periodNs();
    float spread(float amount);

    FireSettings settings_;
    std::minstd_rand random_;
    bool down_ = false;
    int64_t downSinceNs_ = 0;
    int64_t tapPeriodNs_ = 0;   ///< The period of the tap that is under way, drawn when it started.
    int64_t nextPressNs_ = 0;   ///< When the next tap may start; 0 means at once.
    int tapsInBurst_ = 0;
    int64_t onSinceNs_ = 0;     ///< When the aim came onto the target; 0 while it is off.
    int64_t lastOnNs_ = 0;      ///< When the aim was last on it.
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_FIRE_CONTROL_H
