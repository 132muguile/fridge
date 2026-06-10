#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace fridge {

struct Rect2f {
    float x1 = 0.f;
    float y1 = 0.f;
    float x2 = 0.f;
    float y2 = 0.f;

    float width() const { return x2 - x1; }
    float height() const { return y2 - y1; }
    float centerX() const { return (x1 + x2) * 0.5f; }
    float centerY() const { return (y1 + y2) * 0.5f; }
    float area() const { return width() * height(); }
};

/** Expand an axis-aligned box by ratio of its width/height. */
inline Rect2f expandRect(const Rect2f& box, float expand_ratio) {
    const float w = std::max(1.f, box.width());
    const float h = std::max(1.f, box.height());
    const float pad_x = w * expand_ratio;
    const float pad_y = h * expand_ratio;
    return {box.x1 - pad_x, box.y1 - pad_y, box.x2 + pad_x, box.y2 + pad_y};
}

/** True when the center of inner lies inside outer. */
inline bool rectCenterInside(const Rect2f& inner, const Rect2f& outer) {
    return inner.centerX() >= outer.x1 && inner.centerX() <= outer.x2 &&
           inner.centerY() >= outer.y1 && inner.centerY() <= outer.y2;
}

inline float rectIntersectionArea(const Rect2f& a, const Rect2f& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    return std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
}

/** Intersection-over-union for axis-aligned rectangles. */
inline float rectIou(const Rect2f& a, const Rect2f& b) {
    const float inter = rectIntersectionArea(a, b);
    const float area_a = std::max(0.f, a.area());
    const float area_b = std::max(0.f, b.area());
    const float uni = area_a + area_b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

/** Intersection-over-smaller (SAHI IOS); better for asymmetric tile overlaps. */
inline float rectIos(const Rect2f& a, const Rect2f& b) {
    const float inter = rectIntersectionArea(a, b);
    const float smaller = std::min(std::max(0.f, a.area()), std::max(0.f, b.area()));
    return smaller > 0.f ? inter / smaller : 0.f;
}

struct HandDetection {
    int class_id = 0;
    float score = 0.f;
    Rect2f box;
};

// hand_fridge：手是否在交互区（青色矩形）内
enum class HandZone {
    Unknown = 0,
    Outside,
    /** Hand center in entry_boundary band (fridge door opening). */
    Boundary,
    /** Hand center in inside_roi (true fridge interior). */
    Inside
};

enum class TrackQuality {
    Detected = 0,
    Tracked,
    Predicted,
    Stale,
    Lost
};

inline const char* trackQualityName(TrackQuality q) {
    switch (q) {
        case TrackQuality::Detected:
            return "det";
        case TrackQuality::Tracked:
            return "trk";
        case TrackQuality::Predicted:
            return "pred";
        case TrackQuality::Stale:
            return "stale";
        default:
            return "lost";
    }
}

inline bool trackQualityTrustsRknn(TrackQuality q) {
    return q == TrackQuality::Detected;
}

inline bool trackQualityTrustsTracker(TrackQuality q) {
    return q == TrackQuality::Detected || q == TrackQuality::Tracked;
}

enum class InteractionFsmState {
    Idle = 0,
    HandApproach,
    HandInsideTracking,
    HandLeaving,
    AwaitAfterSnapshot,
    AwaitClosedConfirm,
    Done
};

inline const char* interactionFsmStateName(InteractionFsmState s) {
    switch (s) {
        case InteractionFsmState::HandApproach:
            return "approach";
        case InteractionFsmState::HandInsideTracking:
            return "inside";
        case InteractionFsmState::HandLeaving:
            return "leaving";
        case InteractionFsmState::AwaitAfterSnapshot:
            return "await_snapshot";
        case InteractionFsmState::AwaitClosedConfirm:
            return "await_closed";
        case InteractionFsmState::Done:
            return "done";
        default:
            return "idle";
    }
}

inline const char* handZoneName(HandZone z) {
    switch (z) {
        case HandZone::Outside:
            return "outside";
        case HandZone::Boundary:
            return "boundary";
        case HandZone::Inside:
            return "inside";
        default:
            return "unknown";
    }
}

struct FrameMeta {
    int64_t frame_id = 0;
    int64_t timestamp_ms = 0;
    int width = 0;
    int height = 0;
};

enum class GestureType {
    None = 0,
    PutIn,
    TakeOut,
    PassThrough,
    Organize
};

struct GestureResult {
    GestureType type = GestureType::None;
    float confidence = 0.f;
    int track_id = -1;
};

enum class FridgeEventType {
    None = 0,
    HandEnter,
    HandLeave,
    HandInterference,
    PutInCandidate,
    TakeOutCandidate,
    OrganizeCandidate,
    PutInConfirmed,
    TakeOutConfirmed,
    /** Hand says put-in; await closed_baseline to confirm inventory. */
    PutInPending,
    /** Hand says take-out; await closed_baseline to confirm inventory. */
    TakeOutPending,
    OrganizeConfirmed,
    /** Visual baseline established (empty before → items seen); not a put-in. */
    BaselineInitialized,
    /** Before/after stable, same item counts; not organize. */
    NoChange,
    /** Both snapshots empty after stable scan. */
    ScanEmpty,
    /** Scan completed but quality too low for inventory-safe diff. */
    ScanUncertain,
    NeedsReview,
    DoorOpen,
    DoorClosed,
    SessionStart,
    SessionEnd,
    SessionCancel
};

enum class InteractionLifecycle {
    None = 0,
    HandEnter,
    HandLeave
};

struct FridgeEvent {
    FridgeEventType type = FridgeEventType::None;
    GestureType gesture = GestureType::None;
    float confidence = 0.f;
    int track_id = -1;
    int session_id = 0;
    int64_t timestamp_ms = 0;
    std::string reason;
    HandDetection hand;
};

inline const char* gestureTypeName(GestureType t) {
    switch (t) {
        case GestureType::PutIn: return "put_in";
        case GestureType::TakeOut: return "take_out";
        case GestureType::PassThrough: return "pass_through";
        case GestureType::Organize: return "organize";
        default: return "none";
    }
}

inline const char* interactionLifecycleName(InteractionLifecycle e) {
    switch (e) {
        case InteractionLifecycle::HandEnter:
            return "hand_enter";
        case InteractionLifecycle::HandLeave:
            return "hand_leave";
        default:
            return "none";
    }
}

inline const char* fridgeEventTypeName(FridgeEventType t) {
    switch (t) {
        case FridgeEventType::HandEnter:
            return "hand_enter";
        case FridgeEventType::HandLeave:
            return "hand_leave";
        case FridgeEventType::HandInterference:
            return "hand_interference";
        case FridgeEventType::PutInCandidate: return "put_in_candidate";
        case FridgeEventType::TakeOutCandidate: return "take_out_candidate";
        case FridgeEventType::OrganizeCandidate: return "organize_candidate";
        case FridgeEventType::PutInConfirmed: return "put_in_confirmed";
        case FridgeEventType::TakeOutConfirmed: return "take_out_confirmed";
        case FridgeEventType::PutInPending: return "put_in_pending";
        case FridgeEventType::TakeOutPending: return "take_out_pending";
        case FridgeEventType::OrganizeConfirmed: return "organize_confirmed";
        case FridgeEventType::BaselineInitialized: return "baseline_initialized";
        case FridgeEventType::NoChange: return "no_change";
        case FridgeEventType::ScanEmpty: return "scan_empty";
        case FridgeEventType::ScanUncertain: return "scan_uncertain";
        case FridgeEventType::NeedsReview: return "needs_review";
        case FridgeEventType::DoorOpen: return "door_open";
        case FridgeEventType::DoorClosed: return "door_closed";
        case FridgeEventType::SessionStart: return "session_start";
        case FridgeEventType::SessionEnd: return "session_end";
        case FridgeEventType::SessionCancel: return "session_cancel";
        default: return "none";
    }
}

}  // namespace fridge
