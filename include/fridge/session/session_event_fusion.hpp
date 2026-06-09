#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/interaction_types.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace fridge {

/** Per-session before/after snapshots + candidate → confirmed event (door-cycle fusion). */
class SessionEventFusion {
public:
    explicit SessionEventFusion(const AppConfig& cfg);

    void onSessionStart(int session_id,
                        const std::vector<ItemDetection>& seed_before = {});
    void onCandidate(const CandidateInfo& candidate);
    void setBeforeItems(std::vector<ItemDetection> items);
    void setAfterItems(std::vector<ItemDetection> items);

    /** IoU diff + rule fusion; confirmed-only inventory update. */
    std::optional<InteractionRecord> fuseAndApply(int64_t timestamp_ms);

    bool hasBeforeItems() const { return before_ready_; }
    bool hasAfterItems() const { return after_ready_; }
    int sessionId() const { return session_id_; }

private:
    void resetState();

    const AppConfig& cfg_;
    int session_id_ = 0;
    std::vector<ItemDetection> before_items_;
    std::vector<ItemDetection> after_items_;
    std::optional<CandidateInfo> candidate_;
    bool before_ready_ = false;
    bool after_ready_ = false;
};

}  // namespace fridge
