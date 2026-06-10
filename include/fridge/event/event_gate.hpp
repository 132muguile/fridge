#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

namespace fridge {

class EventGate {
public:
    explicit EventGate(const AppConfig& cfg);

    bool acceptLifecycle(InteractionLifecycle lifecycle, int track_id, int64_t timestamp_ms);
    bool accept(const GestureResult& gesture, int64_t timestamp_ms, bool hand_present);
    /** Clear require_hand_leave wait when the active hand track is gone. */
    void notifyHandPresence(bool hand_present);
    FridgeEvent consumePending();

private:
    FridgeEvent mapGesture(const GestureResult& g, int64_t ts) const;

    AppConfig cfg_;
    int64_t last_event_ms_ = 0;
    bool waiting_hand_leave_ = false;
    FridgeEvent pending_;
};

}  // namespace fridge
