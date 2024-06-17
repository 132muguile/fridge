#include "fridge/session/hand_held_sampler.hpp"

#include "fridge/session/hand_held_infer.hpp"

#include <algorithm>

namespace fridge {

HandHeldSampler::HandHeldSampler(const AppConfig& cfg) : cfg_(cfg) {}

void HandHeldSampler::reset() {
    phase_ = HandHeldSamplingPhase::Idle;
    has_enter_box_ = false;
    has_leave_box_ = false;
    leave_started_ms_ = 0;
    enter_samples_.clear();
    leave_samples_.clear();
    evidence_ = {};
    motion_state_ = {};
    hand_track_id_ = -1;
}

void HandHeldSampler::onHandEnter(const Rect2f& hand_box, int hand_track_id) {
    if (!cfg_.hand_held_infer_enabled) {
        return;
    }
    reset();
    hand_track_id_ = hand_track_id;
    enter_hand_box_ = hand_box;
    has_enter_box_ = true;
    phase_ = HandHeldSamplingPhase::Enter;
}

void HandHeldSampler::onHandLeave(const Rect2f& hand_box, int hand_track_id) {
    if (!cfg_.hand_held_infer_enabled) {
        return;
    }
    if (hand_track_id >= 0) {
        hand_track_id_ = hand_track_id;
    }
    leave_hand_box_ = hand_box;
    has_leave_box_ = true;
    finalizeEnterIfNeeded();
    motion_state_ = {};
    phase_ = HandHeldSamplingPhase::Leave;
    leave_started_ms_ = 0;
}

void HandHeldSampler::pushFrame(const Rect2f& hand_box, const std::vector<ItemDetection>& items) {
    if (!cfg_.hand_held_infer_enabled) {
        return;
    }
    if (phase_ == HandHeldSamplingPhase::Enter) {
        if (hand_box.width() > 1.f) {
            enter_hand_box_ = hand_box;
        }
        pushEnterSample(enter_hand_box_, items);
    } else if (phase_ == HandHeldSamplingPhase::Leave) {
        if (hand_box.width() > 1.f) {
            leave_hand_box_ = hand_box;
        }
        pushLeaveSample(leave_hand_box_, items);
    }
}

void HandHeldSampler::tick(int64_t timestamp_ms) {
    if (phase_ == HandHeldSamplingPhase::Leave) {
        if (leave_started_ms_ <= 0) {
            leave_started_ms_ = timestamp_ms;
        }
        tryCompleteLeave(timestamp_ms);
    }
}

void HandHeldSampler::pushEnterSample(const Rect2f& hand_box,
                                        const std::vector<ItemDetection>& items) {
    const int cap = std::max(1, cfg_.hand_held_sample_frames);
    if (static_cast<int>(enter_samples_.size()) >= cap) {
        return;
    }
    enter_samples_.push_back(detectHandHeldOnFrame(cfg_, hand_box, items, &motion_state_));
}

void HandHeldSampler::pushLeaveSample(const Rect2f& hand_box,
                                      const std::vector<ItemDetection>& items) {
    const int cap = std::max(1, cfg_.hand_held_sample_frames);
    if (static_cast<int>(leave_samples_.size()) >= cap) {
        tryCompleteLeave(leave_started_ms_ > 0 ? leave_started_ms_ : 0);
        return;
    }
    leave_samples_.push_back(detectHandHeldOnFrame(cfg_, hand_box, items, &motion_state_));
    if (static_cast<int>(leave_samples_.size()) >= cap) {
        phase_ = HandHeldSamplingPhase::Complete;
        rebuildEvidence();
    }
}

void HandHeldSampler::finalizeEnterIfNeeded() {
    if (enter_samples_.empty() && has_enter_box_) {
        enter_samples_.push_back(detectHandHeldOnFrame(cfg_, enter_hand_box_, {}, &motion_state_));
    }
}

void HandHeldSampler::tryCompleteLeave(int64_t timestamp_ms) {
    if (phase_ != HandHeldSamplingPhase::Leave) {
        return;
    }
    const int cap = std::max(1, cfg_.hand_held_sample_frames);
    const int vote_min = std::max(1, cfg_.hand_held_vote_min);
    const bool enough_samples = static_cast<int>(leave_samples_.size()) >= cap;
    const bool min_votes = static_cast<int>(leave_samples_.size()) >= vote_min;
    const bool timed_out =
        leave_started_ms_ > 0 &&
        timestamp_ms - leave_started_ms_ >= static_cast<int64_t>(cfg_.hand_held_leave_tail_ms);

    if (enough_samples || (timed_out && min_votes)) {
        phase_ = HandHeldSamplingPhase::Complete;
        rebuildEvidence();
    }
}

void HandHeldSampler::rebuildEvidence() {
    evidence_ = aggregateHandHeldSamples(cfg_, enter_samples_, leave_samples_);
    evidence_.hand_track_id = hand_track_id_;
}

bool HandHeldSampler::ready() const {
    return phase_ == HandHeldSamplingPhase::Complete && evidence_.enter_valid &&
           evidence_.leave_valid;
}

}  // namespace fridge
