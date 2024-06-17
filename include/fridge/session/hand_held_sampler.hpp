#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <vector>

namespace fridge {

enum class HandHeldSamplingPhase {
    Idle = 0,
    Enter,
    Leave,
    Complete
};

/** Multi-frame hand-held evidence: enter/leave windows with temporal voting. */
class HandHeldSampler {
public:
    explicit HandHeldSampler(const AppConfig& cfg);

    void reset();
    void onHandEnter(const Rect2f& hand_box, int hand_track_id);
    void onHandLeave(const Rect2f& hand_box, int hand_track_id);
    void pushFrame(const Rect2f& hand_box, const std::vector<ItemDetection>& items);
    void tick(int64_t timestamp_ms);

    bool ready() const;
    HandHeldEvidence evidence() const { return evidence_; }
    HandHeldSamplingPhase phase() const { return phase_; }
    const std::vector<HandHeldFrameSample>& enterSamples() const { return enter_samples_; }
    const std::vector<HandHeldFrameSample>& leaveSamples() const { return leave_samples_; }

private:
    void pushEnterSample(const Rect2f& hand_box, const std::vector<ItemDetection>& items);
    void pushLeaveSample(const Rect2f& hand_box, const std::vector<ItemDetection>& items);
    void finalizeEnterIfNeeded();
    void tryCompleteLeave(int64_t timestamp_ms);
    void rebuildEvidence();

    AppConfig cfg_;
    HandHeldSamplingPhase phase_ = HandHeldSamplingPhase::Idle;
    Rect2f enter_hand_box_{};
    Rect2f leave_hand_box_{};
    bool has_enter_box_ = false;
    bool has_leave_box_ = false;
    int64_t leave_started_ms_ = 0;
    std::vector<HandHeldFrameSample> enter_samples_;
    std::vector<HandHeldFrameSample> leave_samples_;
    HandHeldEvidence evidence_;
    HandHeldMotionState motion_state_;
    int hand_track_id_ = -1;
};

}  // namespace fridge
