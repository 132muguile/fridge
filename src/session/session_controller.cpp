#include "fridge/session/session_controller.hpp"

#include <iostream>

namespace fridge {

SessionController::SessionController(const AppConfig& cfg) : cfg_(cfg) {
    reset();
}

void SessionController::reset() {
    phase_ = SessionBootstrapPhase::BootIdle;
    session_id_ = 0;
    door_ = DoorState::Unknown;
    hand_seen_this_session_ = false;
    hand_present_ = false;
    hand_leave_ms_ = 0;
    bootstrap_complete_ = false;
    pending_.reset();
    last_items_.clear();
    updateGate(door_);
}

void SessionController::emitSession(SessionEventType type, int64_t ts_ms, const std::string& reason) {
    SessionEvent ev;
    ev.type = type;
    ev.session_id = session_id_;
    ev.timestamp_ms = ts_ms;
    ev.reason = reason;
    pending_ = ev;
    const bool quiet = cfg_.log_quiet && !cfg_.post_log_verbose;
    if (!quiet) {
        std::cout << "[session] " << sessionEventTypeName(type) << " id=" << session_id_
                  << " reason=" << reason << "\n";
    } else {
        std::cout << "[event] " << sessionEventTypeName(type) << " id=" << session_id_
                  << " reason=" << reason << "\n";
    }
}

void SessionController::enterPhase(SessionBootstrapPhase next) {
    phase_ = next;
    gate_.phase = next;
}

void SessionController::beginItemScanAfterClose() {
    if (!bootstrap_complete_) {
        bootstrap_complete_ = true;
        std::cout << "[session] bootstrap complete -> operational\n";
    }
    enterPhase(SessionBootstrapPhase::Operational);
}

void SessionController::finishItemScanOnDoorOpen() {
    if (phase_ != SessionBootstrapPhase::ItemScanAfterClose) {
        return;
    }
    if (!bootstrap_complete_) {
        bootstrap_complete_ = true;
        std::cout << "[session] bootstrap complete -> operational (gesture enabled)\n";
    }
    enterPhase(SessionBootstrapPhase::Operational);
}

void SessionController::updateGate(DoorState door) {
    gate_.session_id = session_id_;
    gate_.phase = phase_;
    gate_.allow_hand_infer = false;
    gate_.allow_gesture_candidates = false;
    gate_.allow_item_infer = false;

    auto setClosedDoorItemInfer = [&]() {
        if (!cfg_.item_detector_enabled) {
            return;
        }
        if (cfg_.item_timed_scan_enabled && !cfg_.item_continuous_scan_enabled) {
            return;
        }
        if (door == DoorState::Closed) {
            gate_.allow_item_infer = true;
        }
    };

    if (!cfg_.session_bootstrap_enabled) {
        if (phase_ != SessionBootstrapPhase::ItemScanAfterClose) {
            enterPhase(SessionBootstrapPhase::Operational);
        }
        gate_.allow_hand_infer = door == DoorState::Open || !cfg_.door_gate_infer;
        if (cfg_.door_gate_infer && door == DoorState::Closed) {
            gate_.allow_hand_infer = false;
        }
        gate_.allow_gesture_candidates = gate_.allow_hand_infer;
        setClosedDoorItemInfer();
        return;
    }

    if (!cfg_.door_sensor_enabled && !cfg_.session_hand_fallback) {
        if (phase_ != SessionBootstrapPhase::ItemScanAfterClose) {
            enterPhase(SessionBootstrapPhase::Operational);
        }
        gate_.allow_hand_infer = true;
        gate_.allow_gesture_candidates = true;
        setClosedDoorItemInfer();
        return;
    }

    switch (phase_) {
        case SessionBootstrapPhase::BootIdle:
            setClosedDoorItemInfer();
            break;
        case SessionBootstrapPhase::FirstInteraction:
            gate_.allow_hand_infer = door == DoorState::Open;
            gate_.allow_gesture_candidates = door == DoorState::Open;
            setClosedDoorItemInfer();
            break;
        case SessionBootstrapPhase::ItemScanAfterClose:
            setClosedDoorItemInfer();
            break;
        case SessionBootstrapPhase::Operational:
            gate_.allow_hand_infer = door == DoorState::Open;
            gate_.allow_gesture_candidates = gate_.allow_hand_infer;
            setClosedDoorItemInfer();
            break;
        default:
            break;
    }
}

void SessionController::onDoorChange(DoorState new_state, int64_t timestamp_ms) {
    if (new_state == door_) {
        return;
    }
    const DoorState prev = door_;
    door_ = new_state;

    const bool door_source = cfg_.door_sensor_enabled;
    const bool use_hand_fallback = !door_source && cfg_.session_hand_fallback;

    if (new_state == DoorState::Open) {
        if (door_source || phase_ != SessionBootstrapPhase::BootIdle || use_hand_fallback) {
            ++session_id_;
            hand_seen_this_session_ = false;
            emitSession(SessionEventType::SessionStart, timestamp_ms, "door_open");
        }

        if (phase_ == SessionBootstrapPhase::BootIdle) {
            enterPhase(SessionBootstrapPhase::FirstInteraction);
            std::cout << "[session] bootstrap -> first_interaction (await door_close)\n";
        } else if (phase_ == SessionBootstrapPhase::ItemScanAfterClose) {
            finishItemScanOnDoorOpen();
        }
    }

    if (new_state == DoorState::Closed && prev == DoorState::Open) {
        if (phase_ == SessionBootstrapPhase::FirstInteraction) {
            emitSession(SessionEventType::SessionEnd, timestamp_ms, "door_close");
            beginItemScanAfterClose();
        } else if (phase_ == SessionBootstrapPhase::Operational) {
            emitSession(SessionEventType::SessionEnd, timestamp_ms, "door_close");
            beginItemScanAfterClose();
        }
    }

    updateGate(door_);
}

void SessionController::onHandEnter(int64_t timestamp_ms) {
    hand_present_ = true;
    hand_seen_this_session_ = true;

    if (!cfg_.session_hand_fallback || cfg_.door_sensor_enabled) {
        return;
    }
    if (door_ == DoorState::Closed && phase_ == SessionBootstrapPhase::BootIdle) {
        ++session_id_;
        hand_seen_this_session_ = true;
        emitSession(SessionEventType::SessionStart, timestamp_ms, "hand_enter");
        enterPhase(SessionBootstrapPhase::FirstInteraction);
        updateGate(door_);
    }
}

void SessionController::onHandLeave(int64_t timestamp_ms) {
    hand_present_ = false;
    hand_leave_ms_ = timestamp_ms;

    if (!cfg_.session_hand_fallback || cfg_.door_sensor_enabled) {
        return;
    }
    (void)timestamp_ms;
}

void SessionController::tick(int64_t timestamp_ms, DoorState door) {
    door_ = door;

    if (cfg_.session_hand_fallback && !cfg_.door_sensor_enabled && hand_leave_ms_ > 0 &&
        !hand_present_ && phase_ == SessionBootstrapPhase::FirstInteraction) {
        const int stable = cfg_.session_hand_end_stable_ms;
        if (timestamp_ms - hand_leave_ms_ >= stable) {
            emitSession(SessionEventType::SessionEnd, timestamp_ms, "hand_leave_stable");
            hand_leave_ms_ = 0;
            if (!bootstrap_complete_) {
                bootstrap_complete_ = true;
            }
            enterPhase(SessionBootstrapPhase::Operational);
        }
    }

    updateGate(door);
}

std::optional<SessionEvent> SessionController::consumePendingEvent() {
    if (!pending_) {
        return std::nullopt;
    }
    SessionEvent ev = *pending_;
    pending_.reset();
    return ev;
}

void SessionController::setLastItemDetections(std::vector<ItemDetection> items) {
    last_items_ = std::move(items);
}

bool SessionController::handItemInferActive(int64_t timestamp_ms) const {
    if (!cfg_.item_infer_during_hand_session) {
        return false;
    }
    if (hand_present_) {
        return true;
    }
    if (hand_leave_ms_ <= 0) {
        return false;
    }
    const int tail_ms = std::max({kMinSnapshotDelayMs, cfg_.session_item_after_delay_ms,
                                  cfg_.hand_held_leave_tail_ms, kHandInferGraceMs});
    return timestamp_ms - hand_leave_ms_ <= tail_ms;
}

}  // namespace fridge
