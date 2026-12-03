#include "protocol_a.h"

#include <algorithm>

namespace aimbuddy::touch {

using namespace evdev;

ProtocolAConverter::ProtocolAConverter(int slotCount, bool hasTrackingIds)
    : slotCount_(std::clamp(slotCount, 1, kMaxRealSlots)), hasTrackingIds_(hasTrackingIds) {}

void ProtocolAConverter::onEvent(uint16_t type, uint16_t code, int32_t value, TouchMux* out) {
    if (type == kEvSyn) {
        if (code == kSynDropped) {
            dropping_ = true;   // the rest of this report is lost; the next one lists every finger again
        } else if (code == kSynReport) {
            if (!dropping_) {
                endReport(out);
            }
            dropping_ = false;
            reportCount_ = 0;
            current_ = Finger();
            currentHasValues_ = false;
        } else if (code == kSynMtReport && !dropping_) {
            endFinger();
        }
        return;
    }
    // the single-touch axes and the touch button say nothing the fingers do not; the multiplexer writes its own button
    if (dropping_ || type != kEvAbs || !isContactAxis(code)) {
        return;
    }
    if (code == kAbsMtTrackingId) {
        current_.screenId = value;
    } else {
        current_.values[axisIndex(code)] = value;
        current_.known[axisIndex(code)] = true;
    }
    currentHasValues_ = true;
}

/// One finger of the report has been read. A finger with no place, or a lifted one a driver lists with id -1, is not down.
void ProtocolAConverter::endFinger() {
    const bool placed = current_.known[axisIndex(kAbsMtPositionX)] && current_.known[axisIndex(kAbsMtPositionY)];
    const bool lifted = hasTrackingIds_ && current_.screenId < 0;
    if (currentHasValues_ && placed && !lifted && reportCount_ < slotCount_) {
        if (!hasTrackingIds_) {
            current_.screenId = reportCount_;
        }
        current_.down = true;
        report_[reportCount_++] = current_;
    }
    current_ = Finger();
    currentHasValues_ = false;
}

/// The report is complete: lift the fingers it no longer lists, then pass on the ones it does, each in its slot.
void ProtocolAConverter::endReport(TouchMux* out) {
    if (currentHasValues_) {
        endFinger();   // some drivers end the last finger with the report alone
    }
    bool listed[kMaxRealSlots] = {};
    int slotOfReported[kMaxRealSlots];
    for (int r = 0; r < reportCount_; ++r) {
        slotOfReported[r] = slotFor(report_[r].screenId);
        if (slotOfReported[r] >= 0) {
            listed[slotOfReported[r]] = true;
        }
    }

    bool changed = false;
    for (int slot = 0; slot < slotCount_; ++slot) {
        if (slots_[slot].down && !listed[slot]) {
            out->onRealEvent(kEvAbs, kAbsMtSlot, slot);
            out->onRealEvent(kEvAbs, kAbsMtTrackingId, -1);
            slots_[slot] = Finger();
            changed = true;
        }
    }
    for (int r = 0; r < reportCount_; ++r) {
        int slot = slotOfReported[r];
        if (slot < 0) {
            slot = freeSlot();
            if (slot < 0) {
                continue;   // more fingers than slots: the extra one is left out
            }
        }
        const Finger& now = report_[r];
        Finger& kept = slots_[slot];
        out->onRealEvent(kEvAbs, kAbsMtSlot, slot);
        if (!kept.down) {
            kept = Finger();
            kept.down = true;
            kept.screenId = now.screenId;
            kept.contactId = nextContactId_;
            nextContactId_ = (nextContactId_ + 1) % (kMaxContactId + 1);
            out->onRealEvent(kEvAbs, kAbsMtTrackingId, kept.contactId);
        }
        for (uint16_t code = kMtAxisFirst; code <= kMtAxisLast; ++code) {
            const int index = axisIndex(code);
            if (code == kAbsMtTrackingId || !now.known[index] || (kept.known[index] && kept.values[index] == now.values[index])) {
                continue;
            }
            out->onRealEvent(kEvAbs, code, now.values[index]);
            kept.values[index] = now.values[index];
            kept.known[index] = true;
        }
        changed = true;
    }
    if (changed) {
        out->onRealEvent(kEvSyn, kSynReport, 0);
    }
}

int ProtocolAConverter::slotFor(int32_t screenId) const {
    for (int slot = 0; slot < slotCount_; ++slot) {
        if (slots_[slot].down && slots_[slot].screenId == screenId) {
            return slot;
        }
    }
    return -1;
}

int ProtocolAConverter::freeSlot() const {
    for (int slot = 0; slot < slotCount_; ++slot) {
        if (!slots_[slot].down) {
            return slot;
        }
    }
    return -1;
}

ContactSnapshot ProtocolAConverter::snapshot() const {
    ContactSnapshot snapshot;
    snapshot.currentSlot = 0;
    for (int slot = 0; slot < slotCount_; ++slot) {
        const Finger& finger = slots_[slot];
        snapshot.slots[slot].trackingId = finger.down ? finger.contactId : -1;
        snapshot.slots[slot].values = finger.values;
    }
    return snapshot;
}

}  // namespace aimbuddy::touch
