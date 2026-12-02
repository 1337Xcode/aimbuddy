#include "core/own_character.h"
#include "test_harness.h"

using aimbuddy::ClassRole;
using aimbuddy::Detection;
using aimbuddy::kClipBottom;
using aimbuddy::ModelProfile;
using aimbuddy::ScanRegion;

namespace {

/// The square a phone scans: 400 px around the middle of a 2400 by 1080 screen.
ScanRegion square() {
    ScanRegion region;
    region.left = 1000.0f;
    region.top = 340.0f;
    region.right = 1400.0f;
    region.bottom = 740.0f;
    return region;
}

Detection box(float x, float y, float width, float height, int classId, uint8_t clipFlags = 0) {
    Detection detection;
    detection.x = x;
    detection.y = y;
    detection.width = width;
    detection.height = height;
    detection.score = 0.8f;
    detection.classId = classId;
    detection.clipFlags = clipFlags;
    return detection;
}

}  // namespace

TEST(own_character_is_left_out_with_its_head_for_a_model_without_a_class_for_it) {
    const ModelProfile profile = ModelProfile::parseRoles("body,head", 2);
    Detection detections[4] = {
        box(1100.0f, 560.0f, 120.0f, 180.0f, 0, kClipBottom),   // the player, running out of the bottom of the square
        box(1140.0f, 565.0f, 40.0f, 40.0f, 1),                  // the player's head
        box(1250.0f, 400.0f, 40.0f, 90.0f, 0),                  // an enemy further off
        box(1258.0f, 402.0f, 20.0f, 20.0f, 1),                  // the enemy's head
    };
    const int kept = aimbuddy::removeOwnCharacter(detections, 4, square(), profile);
    CHECK(kept == 2);
    CHECK(detections[0].x == 1250.0f);
    CHECK(detections[1].x == 1258.0f);
}

TEST(own_character_keeps_a_short_box_at_the_bottom_and_a_whole_tall_one) {
    const ModelProfile profile = ModelProfile::parseRoles("body,head", 2);
    Detection detections[2] = {
        box(1100.0f, 680.0f, 40.0f, 60.0f, 0, kClipBottom),   // an enemy's top half over the edge: 0.15 of the square
        box(1180.0f, 380.0f, 120.0f, 300.0f, 0),              // a close enemy, whole inside the square
    };
    CHECK(aimbuddy::removeOwnCharacter(detections, 2, square(), profile) == 2);
}

TEST(own_character_is_left_to_a_model_that_names_an_ignore_class) {
    const ModelProfile profile = ModelProfile::parseRoles("body,head,ignore", 3);
    CHECK(profile.hasIgnoreClass());
    Detection detections[1] = {box(1100.0f, 560.0f, 120.0f, 180.0f, 0, kClipBottom)};
    CHECK(aimbuddy::removeOwnCharacter(detections, 1, square(), profile) == 1);
    CHECK(!ModelProfile::defaultsFor(80).hasIgnoreClass());
}
