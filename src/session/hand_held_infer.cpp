#include "fridge/session/hand_held_infer.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace fridge {

namespace {

struct PhaseVote {
    bool holding = false;
    std::string dominant_class;
    float confidence = 0.f;
};

PhaseVote votePhase(const std::vector<HandHeldFrameSample>& samples, int vote_min) {
    PhaseVote out;
    if (samples.empty()) {
        return out;
    }
    int hold_votes = 0;
    std::map<std::string, int> class_votes;
    float score_sum = 0.f;
    for (const auto& s : samples) {
        if (s.holding) {
            ++hold_votes;
            if (!s.dominant_class.empty()) {
                ++class_votes[s.dominant_class];
            }
            score_sum += std::max(s.held_score, s.best_score);
        }
    }
    const int need = std::max(1, std::min(vote_min, static_cast<int>(samples.size())));
    out.holding = hold_votes >= need;
    if (out.holding) {
        std::string best_cls;
        int best_cnt = 0;
        for (const auto& [cls, cnt] : class_votes) {
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_cls = cls;
            }
        }
        out.dominant_class = best_cls.empty() ? "unknown" : best_cls;
        out.confidence = score_sum / static_cast<float>(hold_votes);
    }
    return out;
}

float distanceScore(const Rect2f& item_box, const Rect2f& hand_box) {
    const float hx = hand_box.centerX();
    const float hy = hand_box.centerY();
    const float ix = item_box.centerX();
    const float iy = item_box.centerY();
    const float dx = ix - hx;
    const float dy = iy - hy;
    const float hand_diag =
        std::sqrt(hand_box.width() * hand_box.width() + hand_box.height() * hand_box.height());
    const float dist = std::sqrt(dx * dx + dy * dy);
    if (hand_diag <= 1.f) {
        return 0.f;
    }
    const float norm = dist / (hand_diag * 1.5f);
    return std::max(0.f, 1.f - norm);
}

}  // namespace

HandHeldFrameSample detectHandHeldOnFrame(const AppConfig& cfg, const Rect2f& hand_box,
                                          const std::vector<ItemDetection>& items) {
    HandHeldFrameSample out;
    if (hand_box.width() <= 1.f || hand_box.height() <= 1.f) {
        return out;
    }

    const Rect2f expanded = expandRect(hand_box, cfg.hand_held_box_expand);
    const float min_score = cfg.hand_held_min_item_score;
    const float min_iou = cfg.hand_held_min_iou;
    const float held_thresh = cfg.hand_held_score_threshold;

    float best_held = 0.f;
    for (const auto& it : items) {
        if (it.score < min_score) {
            continue;
        }
        const float iou = rectIou(it.box, expanded);
        const bool center_in = rectCenterInside(it.box, expanded);
        if (!center_in && iou < min_iou) {
            continue;
        }
        const float iou_score = std::min(1.f, iou / std::max(min_iou, 0.05f));
        const float center_score = center_in ? 1.f : 0.f;
        const float dist_score = distanceScore(it.box, hand_box);
        const float held_score = 0.35f * it.score + 0.30f * iou_score + 0.20f * center_score +
                                 0.15f * dist_score;
        if (held_score > best_held) {
            best_held = held_score;
            out.dominant_class = it.class_name;
            out.best_score = it.score;
            out.held_score = held_score;
        }
    }
    out.holding = best_held >= held_thresh;
    return out;
}

HandHeldEvidence aggregateHandHeldSamples(const AppConfig& cfg,
                                          const std::vector<HandHeldFrameSample>& enter_samples,
                                          const std::vector<HandHeldFrameSample>& leave_samples) {
    HandHeldEvidence out;
    const int vote_min = std::max(1, cfg.hand_held_vote_min);

    if (!enter_samples.empty()) {
        const PhaseVote enter = votePhase(enter_samples, vote_min);
        out.enter_valid = true;
        out.enter_sample_count = static_cast<int>(enter_samples.size());
        out.holding_on_enter = enter.holding;
        out.class_on_enter = enter.dominant_class;
        out.confidence_enter = enter.confidence;
    }
    if (!leave_samples.empty()) {
        const PhaseVote leave = votePhase(leave_samples, vote_min);
        out.leave_valid = true;
        out.leave_sample_count = static_cast<int>(leave_samples.size());
        out.holding_on_leave = leave.holding;
        out.class_on_leave = leave.dominant_class;
        out.confidence_leave = leave.confidence;
    }
    return out;
}

HandHeldInferredAction inferHandHeldAction(const HandHeldEvidence& evidence) {
    if (!evidence.enter_valid || !evidence.leave_valid) {
        return HandHeldInferredAction::Unknown;
    }
    if (evidence.holding_on_enter && !evidence.holding_on_leave) {
        return HandHeldInferredAction::PutIn;
    }
    if (!evidence.holding_on_enter && evidence.holding_on_leave) {
        return HandHeldInferredAction::TakeOut;
    }
    if (!evidence.holding_on_enter && !evidence.holding_on_leave) {
        return HandHeldInferredAction::None;
    }
    return HandHeldInferredAction::Ambiguous;
}

}  // namespace fridge
