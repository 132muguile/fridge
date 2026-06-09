#include "fridge/session/session_event_fusion.hpp"

#include "fridge/session/event_fusion.hpp"
#include "fridge/inventory/item_diff.hpp"

#include <iostream>

namespace fridge {

SessionEventFusion::SessionEventFusion(const AppConfig& cfg) : cfg_(cfg) {}

void SessionEventFusion::resetState() {
    before_items_.clear();
    after_items_.clear();
    candidate_.reset();
    before_ready_ = false;
    after_ready_ = false;
}

void SessionEventFusion::onSessionStart(int session_id,
                                          const std::vector<ItemDetection>& seed_before) {
    session_id_ = session_id;
    resetState();
    if (!seed_before.empty()) {
        setBeforeItems(seed_before);
        std::cout << "[session_fusion] seed before_items from closed_baseline n="
                  << seed_before.size() << " session=" << session_id_ << "\n";
    }
}

void SessionEventFusion::onCandidate(const CandidateInfo& candidate) {
    candidate_ = candidate;
}

void SessionEventFusion::setBeforeItems(std::vector<ItemDetection> items) {
    before_items_ = std::move(items);
    before_ready_ = true;
    std::cout << "[session_fusion] before_items n=" << before_items_.size()
              << " session=" << session_id_ << "\n";
}

void SessionEventFusion::setAfterItems(std::vector<ItemDetection> items) {
    after_items_ = std::move(items);
    after_ready_ = true;
    std::cout << "[session_fusion] after_items n=" << after_items_.size()
              << " session=" << session_id_ << "\n";
}

std::optional<InteractionRecord> SessionEventFusion::fuseAndApply(int64_t timestamp_ms) {
    if (!after_ready_) {
        std::cout << "[session_fusion] skip fuse: after_items not ready session=" << session_id_
                  << "\n";
        return std::nullopt;
    }
    if (!before_ready_) {
        std::cout << "[session_fusion] warn: before_items empty, diff vs empty session="
                  << session_id_ << "\n";
    }

    InteractionRecord record;
    record.session_id = session_id_;
    record.timestamp_ms = timestamp_ms;
    record.before_items = before_items_;
    record.after_items = after_items_;
    record.candidate = candidate_;
    record.item_delta =
        diffItems(before_items_, after_items_, cfg_.item_diff_iou_thresh, true);

    FusionInput fin;
    fin.candidate = candidate_;
    fin.item_delta = record.item_delta;
    fin.confirm_threshold = cfg_.fusion_confirm_threshold;
    fin.review_threshold = cfg_.fusion_review_threshold;
    if (candidate_) {
        record.fusion_gesture_score = candidate_->confidence;
    }

    record.confirmed = fuseInteraction(fin);
    if (record.confirmed) {
        record.fusion_final_score = record.confirmed->confidence;
    }

    std::cout << "[session_fusion] fused session=" << session_id_
              << " before=" << before_items_.size() << " after=" << after_items_.size()
              << " delta=" << record.item_delta.size()
              << " candidate="
              << (candidate_ ? fridgeEventTypeName(candidate_->type) : "none")
              << " confirmed="
              << (record.confirmed ? fridgeEventTypeName(record.confirmed->type) : "none")
              << "\n";

    before_ready_ = false;
    after_ready_ = false;
    candidate_.reset();
    return record;
}

}  // namespace fridge
