#include "fridge/session/hand_held_sampler.hpp"

#include "fridge/session/hand_held_infer.hpp"

namespace fridge {

HandHeldSampler::HandHeldSampler(const AppConfig& cfg) : cfg_(cfg) {}

void HandHeldSampler::reset() {
    has_enter_box_ = false;
    has_leave_box_ = false;
    enter_snapshot_done_ = false;
    leave_snapshot_done_ = false;
    enter_samples_.clear();
    leave_samples_.clear();
    evidence_ = {};
}

void HandHeldSampler::onHandEnter(const Rect2f& hand_box) {
    if (!cfg_.hand_held_infer_enabled) {
        return;
    }
    enter_hand_box_ = hand_box;
    has_enter_box_ = true;
    enter_snapshot_done_ = false;
    leave_snapshot_done_ = false;
    enter_samples_.clear();
    leave_samples_.clear();
    evidence_ = {};
}

void HandHeldSampler::onHandLeave(const Rect2f& hand_box) {
    if (!cfg_.hand_held_infer_enabled) {
        return;
    }
    leave_hand_box_ = hand_box;
    has_leave_box_ = true;
}

void HandHeldSampler::onEnterHandheldSnapshot(const std::vector<ItemDetection>& items) {
    if (!cfg_.hand_held_infer_enabled || !has_enter_box_) {
        return;
    }
    enter_samples_.clear();
    enter_samples_.push_back(detectHandHeldOnFrame(cfg_, enter_hand_box_, items));
    enter_snapshot_done_ = true;
    rebuildEvidence();
}

void HandHeldSampler::onLeaveHandheldSnapshot(const std::vector<ItemDetection>& items) {
    if (!cfg_.hand_held_infer_enabled || !has_leave_box_) {
        return;
    }
    leave_samples_.clear();
    leave_samples_.push_back(detectHandHeldOnFrame(cfg_, leave_hand_box_, items));
    leave_snapshot_done_ = true;
    rebuildEvidence();
}

void HandHeldSampler::rebuildEvidence() {
    if (!enter_snapshot_done_ || !leave_snapshot_done_) {
        return;
    }
    evidence_ = aggregateHandHeldSamples(cfg_, enter_samples_, leave_samples_);
}

bool HandHeldSampler::ready() const {
    return enter_snapshot_done_ && leave_snapshot_done_ && evidence_.enter_valid &&
           evidence_.leave_valid;
}

}  // namespace fridge
