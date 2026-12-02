#ifndef AIMBUDDY_CORE_OWN_CHARACTER_H
#define AIMBUDDY_CORE_OWN_CHARACTER_H

#include "model_profile.h"
#include "tracker.h"

namespace aimbuddy {

/**
 * Leaves out the player's own character for a model that has no class of its own for it.
 *
 * In a third-person game the player stands just below the crosshair and the body runs out of the bottom of the region
 * the detector scans, so a body box cut off by that edge and at least kOwnCharacterMinHeight of the region tall is
 * taken for the player. A head inside such a box goes with it. On the third-person test clips this took out 98.9% of
 * the frames showing the own character in the region and 3.7% of the frames showing another player there; on the
 * tuning clips 99.6% and none.
 *
 * Removes those detections in place and returns how many are left. A model with an ignore class keeps everything:
 * it leaves the player out itself.
 */
int removeOwnCharacter(Detection* detections, int count, const ScanRegion& scanned, const ModelProfile& profile);

/// The least height, as a share of the scanned region's, of a body box cut off at its bottom that is the player.
constexpr float kOwnCharacterMinHeight = 0.3f;

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_OWN_CHARACTER_H
