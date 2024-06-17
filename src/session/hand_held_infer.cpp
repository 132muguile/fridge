#include "fridge/session/hand_held_infer.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace fridge {

namespace {

Rect2f expandBox(const Rect2f& b, float expand_ratio) {
    const float w = std::max(1.f, b.x2 - b.x1);
    const float h = std::max(1.f, b.y2 - b.y1);
    const float pad_x = w * expand_ratio;
    const float pad_y = h * expand_ratio;
    return {b.x1 - pad_x, b.y1 - pad_y, b.x2 + pad_x, b.y2 + pad_y};
}

bool centerInside(const Rect2f& inner, const Rect2f& outer) {
    const float cx = 0.5f * (inner.x1 + inner.x2);
    const float cy = 0.5f * (inner.y1 + inner.y2);
    return cx >= outer.x1 && cx <= outer.x2 && cy >= outer.y1 && cy <= outer.y2;
}

float boxIou(const Rect2f& a, const Rect2f& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
    const float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    const float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

HandHeldEvidence votePhase(const std::vector<HandHeldFrameSample>& samples, int vote_min) {
    HandHeldEvidence out;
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
            score_sum += s.best_score;
        }
    }
    const int need = std::max(1, std::min(vote_min, static_cast<int>(samples.size())));
    const bool holding = hold_votes >= need;
    if (holding) {
        std::string best_cls;
        int best_cnt = 0;
        for (const auto& [cls, cnt] : class_votes) {
            if (cnt > best_cnt) {
                best_cnt = cnt;
                best_cls = cls;
            }
        }
        out.holding_on_enter = true;
        out.class_on_enter = best_cls.empty() ? "unknown" : best_cls;
        out.confidence_enter = score_sum / static_cast<float>(hold_votes);
    }
    return out;
}

}  // namespace

HandHeldFrameSample detectHandHeldOnFrame(const AppConfig& cfg, const Rect2f& hand_box,
                                          const std::vector<ItemDetection>& items) {
    HandHeldFrameSample out;
    const Rect2f expanded = expandBox(hand_box, cfg.hand_held_box_expand);
    const float min_score = cfg.hand_held_min_item_score;
    const float min_iou = cfg.hand_held_min_iou;

    for (const auto& it : items) {
        if (it.score < min_score) {
            continue;
        }
        if (!centerInside(it.box, expanded) && boxIou(it.box, expanded) < min_iou) {
            continue;
        }
        if (!out.holding || it.score > out.best_score) {
            out.holding = true;
            out.dominant_class = it.class_name;
            out.best_score = it.score;
        }
    }
    return out;
}

HandHeldEvidence aggregateHandHeldSamples(const AppConfig& cfg,
                                          const std::vector<HandHeldFrameSample>& enter_samples,
                                          const std::vector<HandHeldFrameSample>& leave_samples) {
    HandHeldEvidence out;
    const int vote_min = std::max(1, cfg.hand_held_vote_min);

    if (!enter_samples.empty()) {
        const HandHeldEvidence enter = votePhase(enter_samples, vote_min);
        out.enter_valid = true;
        out.holding_on_enter = enter.holding_on_enter;
        out.class_on_enter = enter.class_on_enter;
        out.confidence_enter = enter.confidence_enter;
    }
    if (!leave_samples.empty()) {
        const HandHeldEvidence leave = votePhase(leave_samples, vote_min);
        out.leave_valid = true;
        out.holding_on_leave = leave.holding_on_enter;
        out.class_on_leave = leave.class_on_enter;
        out.confidence_leave = leave.confidence_enter;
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
