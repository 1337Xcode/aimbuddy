#ifndef AIMBUDDY_CORE_PROTOCOL_A_H
#define AIMBUDDY_CORE_PROTOCOL_A_H

#include <array>
#include <cstdint>

#include "touch_mux.h"

namespace aimbuddy::touch {

/**
 * Reads a touchscreen that speaks the old multi-touch protocol A and tells a TouchMux what a protocol B screen would.
 *
 * A protocol A screen numbers no slots. Each report lists every finger that is down, one after the other, each ended
 * by SYN_MT_REPORT, with a tracking id when the driver gives one (Huawei's and Honor's do, from 0 to 15). This gives
 * each finger a slot of its own for as long as it is down and a new contact id each time it touches, writes what
 * changed as protocol B, and lifts the fingers a report no longer lists. A report always lists every finger, so after
 * lost events the next one puts things right; this never asks the multiplexer to catch up.
 *
 * No input or output. Not thread safe.
 */
class ProtocolAConverter {
public:
    /// `slotCount` slots, at most kMaxRealSlots; `hasTrackingIds` says whether the screen numbers its fingers.
    ProtocolAConverter(int slotCount, bool hasTrackingIds);

    /// Feeds one event of the real screen, and passes on to `out` what changed when a report ends.
    void onEvent(uint16_t type, uint16_t code, int32_t value, TouchMux* out);

    /// The fingers down as of the last report, as a protocol B screen would answer EVIOCGMTSLOTS.
    ContactSnapshot snapshot() const;

    /// SYN_MT_REPORT: the end of one finger in a protocol A report.
    static constexpr uint16_t kSynMtReport = 2;

private:
    struct Finger {
        bool down = false;
        int32_t screenId = -1;     ///< The id the screen gave it, or its place in the report when it gives none.
        int32_t contactId = -1;    ///< The id it has as a protocol B contact, new for each touch.
        std::array<int32_t, evdev::kMtAxisCount> values{};
        std::array<bool, evdev::kMtAxisCount> known{};
    };

    void endFinger();
    void endReport(TouchMux* out);
    int slotFor(int32_t screenId) const;
    int freeSlot() const;

    int slotCount_;
    bool hasTrackingIds_;
    std::array<Finger, kMaxRealSlots> slots_{};        ///< The fingers as passed on, by slot.
    std::array<Finger, kMaxRealSlots> report_{};       ///< The fingers of the report being read.
    int reportCount_ = 0;
    Finger current_;                                   ///< The finger being read, until its SYN_MT_REPORT.
    bool currentHasValues_ = false;
    bool dropping_ = false;                            ///< Events were lost: skip to the end of the report.
    int32_t nextContactId_ = 0;
};

}  // namespace aimbuddy::touch

#endif  // AIMBUDDY_CORE_PROTOCOL_A_H
