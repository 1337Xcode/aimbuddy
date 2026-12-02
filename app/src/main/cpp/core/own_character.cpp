#include "own_character.h"

namespace aimbuddy {

namespace {

/// True when a body box runs out of the bottom of the region and is tall enough to be the player standing there.
bool looksLikeOwnBody(const Detection& detection, const ModelProfile& profile, float regionHeight) {
    return profile.roleOf(detection.classId) == ClassRole::kBody && (detection.clipFlags & kClipBottom) != 0 &&
           detection.height >= kOwnCharacterMinHeight * regionHeight;
}

/// True when the centre of a box lies inside another.
bool centreInside(const Detection& inner, const Detection& outer) {
    const float centreX = inner.x + inner.width * 0.5f;
    const float centreY = inner.y + inner.height * 0.5f;
    return centreX >= outer.x && centreX <= outer.x + outer.width && centreY >= outer.y &&
           centreY <= outer.y + outer.height;
}

}  // namespace

int removeOwnCharacter(Detection* detections, int count, const ScanRegion& scanned, const ModelProfile& profile) {
    if (profile.hasIgnoreClass() || count <= 0) {
        return count;
    }
    const float regionHeight = scanned.bottom - scanned.top;

    // find the player's body first, then drop it and every head on it
    bool own[kMaxDetections] = {};
    int ownBodies[kMaxDetections];
    int ownBodyCount = 0;
    for (int i = 0; i < count && i < kMaxDetections; ++i) {
        if (looksLikeOwnBody(detections[i], profile, regionHeight)) {
            own[i] = true;
            ownBodies[ownBodyCount++] = i;
        }
    }
    if (ownBodyCount == 0) {
        return count;
    }
    for (int i = 0; i < count && i < kMaxDetections; ++i) {
        if (profile.roleOf(detections[i].classId) != ClassRole::kHead) {
            continue;
        }
        for (int b = 0; b < ownBodyCount; ++b) {
            if (centreInside(detections[i], detections[ownBodies[b]])) {
                own[i] = true;
                break;
            }
        }
    }

    int kept = 0;
    for (int i = 0; i < count && i < kMaxDetections; ++i) {
        if (!own[i]) {
            detections[kept++] = detections[i];
        }
    }
    return kept;
}

}  // namespace aimbuddy
