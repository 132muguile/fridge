#pragma once

#include "fridge/core/types.hpp"

#include <cstdint>
#include <string>

namespace fridge {

enum class DoorState {
    Unknown = 0,
    Open,
    Closed
};

inline const char* doorStateName(DoorState s) {
    switch (s) {
        case DoorState::Open:
            return "open";
        case DoorState::Closed:
            return "closed";
        default:
            return "unknown";
    }
}

enum class SessionEventType {
    None = 0,
    SessionStart,
    SessionEnd,
    SessionCancel
};

inline const char* sessionEventTypeName(SessionEventType t) {
    switch (t) {
        case SessionEventType::SessionStart:
            return "session_start";
        case SessionEventType::SessionEnd:
            return "session_end";
        case SessionEventType::SessionCancel:
            return "session_cancel";
        default:
            return "none";
    }
}

/** Bootstrap: boot_idle -> first open/close -> operational; item scan on every door close. */
enum class SessionBootstrapPhase {
    BootIdle = 0,
    FirstInteraction,
    ItemScanAfterClose,
    Operational
};

inline const char* sessionBootstrapPhaseName(SessionBootstrapPhase p) {
    switch (p) {
        case SessionBootstrapPhase::BootIdle:
            return "boot_idle";
        case SessionBootstrapPhase::FirstInteraction:
            return "first_interaction";
        case SessionBootstrapPhase::ItemScanAfterClose:
            return "item_scan";
        case SessionBootstrapPhase::Operational:
            return "operational";
        default:
            return "unknown";
    }
}

struct SessionEvent {
    SessionEventType type = SessionEventType::None;
    int session_id = 0;
    int64_t timestamp_ms = 0;
    std::string reason;
};

/** Per-frame pipeline gates decided by session controller. */
struct SessionGate {
    bool allow_hand_infer = false;
    bool allow_gesture_candidates = false;
    bool allow_item_infer = false;
    SessionBootstrapPhase phase = SessionBootstrapPhase::BootIdle;
    int session_id = 0;
};

constexpr int kMinSnapshotDelayMs = 100;
/** Extra grace after hand_leave before stopping item infer during open session. */
constexpr int kHandInferGraceMs = 800;

/** Interaction orchestrator pipeline (session × hand × item fusion). */
enum class InteractionPipelinePhase {
    Standby = 0,
    DoorOpen,
    BeforeItemScan,
    HandInteraction,
    DoorClose,
    AfterItemScan,
    EventFusion,
    Complete
};

inline const char* interactionPipelinePhaseName(InteractionPipelinePhase p) {
    switch (p) {
        case InteractionPipelinePhase::DoorOpen:
            return "door_open";
        case InteractionPipelinePhase::BeforeItemScan:
            return "before_item_scan";
        case InteractionPipelinePhase::HandInteraction:
            return "hand_interaction";
        case InteractionPipelinePhase::DoorClose:
            return "door_close";
        case InteractionPipelinePhase::AfterItemScan:
            return "after_item_scan";
        case InteractionPipelinePhase::EventFusion:
            return "event_fusion";
        case InteractionPipelinePhase::Complete:
            return "complete";
        default:
            return "standby";
    }
}

struct ItemDetection {
    std::string class_name;
    float score = 0.f;
    Rect2f box;
};

}  // namespace fridge
