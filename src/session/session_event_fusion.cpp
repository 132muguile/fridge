#include "fridge/session/session_event_fusion.hpp"

#include "fridge/session/baseline_trust.hpp"
#include "fridge/session/event_fusion.hpp"
#include "fridge/inventory/item_diff.hpp"

#include <iostream>

namespace fridge {
namespace {

void logBaselineMeta(const char* label, const BaselineMeta& m) {
    std::cout << label << " observed=" << (m.observed ? "yes" : "no")
              << " stable=" << (m.stable ? "yes" : "no")
              << " inventory_safe=" << (m.inventory_safe ? "yes" : "no")
              << " manual=" << (m.manual_verified ? "yes" : "no")
              << " src=" << (m.source.empty() ? "?" : m.source)
              << " max=" << m.max_score;
}

}  // namespace

SessionEventFusion::SessionEventFusion(const AppConfig& cfg) : cfg_(cfg) {}

void SessionEventFusion::resetState() {
    before_items_.clear();
    after_items_.clear();
    during_items_.clear();
    before_meta_ = {};
    after_meta_ = {};
    candidate_.reset();
    before_ready_ = false;
    after_ready_ = false;
}

void SessionEventFusion::onSessionStart(int session_id,
                                          const std::vector<ItemDetection>& seed_before) {
    session_id_ = session_id;
    resetState();
    if (!seed_before.empty()) {
        BaselineMeta meta =
            makeBaselineMeta(seed_before, 1, 0, cfg_, "init", true);
        setBeforeItems(seed_before, meta);
        std::cout << "[session_fusion] seed before_items n=" << seed_before.size()
                  << " session=" << session_id_ << "\n";
    } else {
        std::cout << "[session_fusion] session start (before pending confirm) session="
                  << session_id_ << "\n";
    }
}

void SessionEventFusion::onSessionCancel(int session_id) {
    session_id_ = session_id;
    resetState();
    std::cout << "[session_fusion] session cancel reset session=" << session_id_ << "\n";
}

void SessionEventFusion::onCandidate(const CandidateInfo& candidate) {
    candidate_ = candidate;
}

void SessionEventFusion::setBeforeItems(std::vector<ItemDetection> items, BaselineMeta meta) {
    before_items_ = std::move(items);
    before_meta_ = std::move(meta);
    before_ready_ = before_meta_.stable || before_meta_.manual_verified;
    std::cout << "[session_fusion] before_items n=" << before_items_.size() << " ";
    logBaselineMeta("trust", before_meta_);
    std::cout << " quality=" << before_meta_.quality_score << " age_ms=" << before_meta_.age_ms
              << " frames=" << before_meta_.frame_count << " session=" << session_id_ << "\n";
}

void SessionEventFusion::markBeforeInvalid(BaselineMeta meta) {
    before_items_.clear();
    before_meta_ = std::move(meta);
    before_meta_.observed = false;
    before_meta_.stable = false;
    before_meta_.inventory_safe = false;
    before_ready_ = true;
    std::cout << "[session_fusion] before_invalid session=" << session_id_ << "\n";
}

void SessionEventFusion::setAfterItems(std::vector<ItemDetection> items, BaselineMeta meta) {
    after_items_ = std::move(items);
    after_meta_ = std::move(meta);
    after_ready_ = after_meta_.observed;
    std::cout << "[session_fusion] after_items n=" << after_items_.size() << " ";
    logBaselineMeta("trust", after_meta_);
    std::cout << " quality=" << after_meta_.quality_score
              << " frames=" << after_meta_.frame_count << " session=" << session_id_ << "\n";
}

void SessionEventFusion::setDuringItems(std::vector<ItemDetection> items) {
    during_items_ = std::move(items);
    std::cout << "[session_fusion] during_items n=" << during_items_.size()
              << " session=" << session_id_ << "\n";
}

std::optional<InteractionRecord> SessionEventFusion::fuseAndApply(int64_t timestamp_ms,
                                                                  bool session_had_hand,
                                                                  bool session_complete) {
    if (!after_ready_) {
        std::cout << "[session_fusion] skip fuse: after_items not ready session=" << session_id_
                  << "\n";
        return std::nullopt;
    }
    if (!before_ready_) {
        std::cout << "[session_fusion] before never confirmed -> before_invalid session="
                  << session_id_ << "\n";
        markBeforeInvalid();
    }

    InteractionRecord record;
    record.session_id = session_id_;
    record.timestamp_ms = timestamp_ms;
    record.before_items = before_items_;
    record.after_items = after_items_;
    record.during_items = during_items_;
    record.before_baseline = before_meta_;
    record.after_baseline = after_meta_;
    record.candidate = candidate_;
    populateTieredItemDiff(record, cfg_);

    FusionContext ctx = fusionContextFromRecord(record, cfg_, session_had_hand, session_complete);
    const FusionDecision decision = decideFusion(ctx);
    applyFusionDecisionToRecord(record, decision);

    std::cout << "[session_fusion] fused session=" << session_id_
              << " before=" << before_items_.size() << " after=" << after_items_.size()
              << " before ";
    logBaselineMeta("", before_meta_);
    std::cout << " after ";
    logBaselineMeta("", after_meta_);
    std::cout << " delta=" << record.item_delta.size()
              << " candidate="
              << (candidate_ ? fridgeEventTypeName(candidate_->type) : "none")
              << " tier=" << record.fusion_decision_tier
              << " confirmed="
              << (record.confirmed ? fridgeEventTypeName(record.confirmed->type) : "none")
              << " final=" << record.fusion_final_score;
    if (!record.fusion_review_reason.empty()) {
        std::cout << " review_reason=" << record.fusion_review_reason;
    }
    std::cout << "\n";

    before_ready_ = false;
    after_ready_ = false;
    candidate_.reset();
    return record;
}

}  // namespace fridge
