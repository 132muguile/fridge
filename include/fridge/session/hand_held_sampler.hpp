#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/session_types.hpp"

#include <vector>

namespace fridge {

/** Hand-held evidence from enter/leave snapshots + cached hand boxes at those moments. */
class HandHeldSampler {
public:
    explicit HandHeldSampler(const AppConfig& cfg);

    void reset();
    void onHandEnter(const Rect2f& hand_box);
    void onHandLeave(const Rect2f& hand_box);

    void onEnterHandheldSnapshot(const std::vector<ItemDetection>& items);
    void onLeaveHandheldSnapshot(const std::vector<ItemDetection>& items);

    bool ready() const;
    HandHeldEvidence evidence() const { return evidence_; }

private:
    void rebuildEvidence();

    AppConfig cfg_;
    Rect2f enter_hand_box_{};
    Rect2f leave_hand_box_{};
    bool has_enter_box_ = false;
    bool has_leave_box_ = false;
    bool enter_snapshot_done_ = false;
    bool leave_snapshot_done_ = false;
    std::vector<HandHeldFrameSample> enter_samples_;
    std::vector<HandHeldFrameSample> leave_samples_;
    HandHeldEvidence evidence_;
};

}  // namespace fridge
