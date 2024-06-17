#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"

#include <optional>
#include <vector>

namespace fridge {

/**
 * Session boundaries + simulation bootstrap.
 * door_open -> session_start; door_close -> session_end + continuous item infer while closed.
 */
class SessionController {
public:
    explicit SessionController(const AppConfig& cfg);

    void reset();

    /** Call once per frame after door sensor poll. */
    void onDoorChange(DoorState new_state, int64_t timestamp_ms);

    /** Notify hand lifecycle for bootstrap + hand-fallback sessions. */
    void onHandEnter(int64_t timestamp_ms);
    void onHandLeave(int64_t timestamp_ms);

    void tick(int64_t timestamp_ms, DoorState door);

    SessionGate gate() const { return gate_; }
    SessionBootstrapPhase phase() const { return phase_; }
    int sessionId() const { return session_id_; }
    bool handSeenThisSession() const { return hand_seen_this_session_; }
    /** Hand in ROI or shortly after leave (for after snapshot + item infer). */
    bool handItemInferActive(int64_t timestamp_ms) const;

    std::optional<SessionEvent> consumePendingEvent();

    const std::vector<ItemDetection>& lastItemDetections() const { return last_items_; }
    void setLastItemDetections(std::vector<ItemDetection> items);

private:
    void emitSession(SessionEventType type, int64_t ts_ms, const std::string& reason);
    void enterPhase(SessionBootstrapPhase next);
    void beginItemScanAfterClose();
    void finishItemScanOnDoorOpen();
    void updateGate(DoorState door);

    AppConfig cfg_;
    SessionBootstrapPhase phase_ = SessionBootstrapPhase::BootIdle;
    SessionGate gate_;
    int session_id_ = 0;
    DoorState door_ = DoorState::Unknown;

    bool hand_seen_this_session_ = false;
    bool hand_present_ = false;
    int64_t hand_leave_ms_ = 0;

    bool bootstrap_complete_ = false;

    std::optional<SessionEvent> pending_;
    std::vector<ItemDetection> last_items_;
};

}  // namespace fridge
