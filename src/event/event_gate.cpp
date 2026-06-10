#include "fridge/event/event_gate.hpp"

namespace fridge {

EventGate::EventGate(const AppConfig& cfg) : cfg_(cfg) {}

FridgeEvent EventGate::mapGesture(const GestureResult& g, int64_t ts) const {
    FridgeEvent e;
    e.timestamp_ms = ts;
    e.gesture = g.type;
    e.confidence = g.confidence;
    e.track_id = g.track_id;

    switch (g.type) {
        case GestureType::PutIn:
            e.type = FridgeEventType::PutInCandidate;
            break;
        case GestureType::TakeOut:
            e.type = FridgeEventType::TakeOutCandidate;
            break;
        case GestureType::Organize:
            e.type = FridgeEventType::OrganizeCandidate;
            break;
        case GestureType::PassThrough:
            e.type = FridgeEventType::HandInterference;
            break;
        default:
            e.type = FridgeEventType::None;
            break;
    }
    return e;
}

bool EventGate::acceptLifecycle(InteractionLifecycle lifecycle, int track_id, int64_t timestamp_ms) {
    if (lifecycle == InteractionLifecycle::None) {
        return false;
    }
    pending_.type = lifecycle == InteractionLifecycle::HandEnter ? FridgeEventType::HandEnter
                                                                 : FridgeEventType::HandLeave;
    pending_.gesture = GestureType::None;
    pending_.confidence = 1.f;
    pending_.track_id = track_id;
    pending_.timestamp_ms = timestamp_ms;
    return true;
}

bool EventGate::accept(const GestureResult& gesture, int64_t timestamp_ms, bool hand_present) {
    if (waiting_hand_leave_) {
        if (!hand_present) {
            waiting_hand_leave_ = false;
        }
        return false;
    }

    if (gesture.type == GestureType::None || gesture.confidence < cfg_.gesture_confidence) {
        return false;
    }

    if (timestamp_ms - last_event_ms_ < cfg_.event_cooldown_ms) {
        return false;
    }

    pending_ = mapGesture(gesture, timestamp_ms);
    last_event_ms_ = timestamp_ms;

    if (cfg_.require_hand_leave &&
        (gesture.type == GestureType::PutIn || gesture.type == GestureType::TakeOut)) {
        waiting_hand_leave_ = true;
    }

    return true;
}

void EventGate::notifyHandPresence(bool hand_present) {
    if (waiting_hand_leave_ && !hand_present) {
        waiting_hand_leave_ = false;
    }
}

FridgeEvent EventGate::consumePending() {
    FridgeEvent e = pending_;
    pending_.type = FridgeEventType::None;
    return e;
}

}  // namespace fridge
