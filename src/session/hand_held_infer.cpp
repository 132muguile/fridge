#include "fridge/session/hand_held_infer.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace fridge {

namespace {

constexpr float kSameMotionCosThreshold = 0.55f;
constexpr float kNearHandStreakBonus = 0.04f;
constexpr float kOcclusionHeldScore = 0.42f;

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
        const bool hold_vote =
            s.holding || s.contact_state == HandContactState::Contact ||
            s.contact_state == HandContactState::Occluded;
        if (hold_vote) {
            ++hold_votes;
            if (!s.dominant_class.empty()) {
                ++class_votes[s.dominant_class];
            }
            score_sum += std::max({s.contact_score, s.held_score, s.best_score});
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

float sameMotionScore(const Rect2f& prev_hand, const Rect2f& hand_box, const Rect2f& prev_item,
                      const Rect2f& item_box) {
    const float hand_vx = hand_box.centerX() - prev_hand.centerX();
    const float hand_vy = hand_box.centerY() - prev_hand.centerY();
    const float item_vx = item_box.centerX() - prev_item.centerX();
    const float item_vy = item_box.centerY() - prev_item.centerY();
    const float hand_mag = std::sqrt(hand_vx * hand_vx + hand_vy * hand_vy);
    const float item_mag = std::sqrt(item_vx * item_vx + item_vy * item_vy);
    if (hand_mag < 1.5f || item_mag < 1.5f) {
        return 0.f;
    }
    const float dot = hand_vx * item_vx + hand_vy * item_vy;
    const float cos_sim = dot / (hand_mag * item_mag);
    if (cos_sim < kSameMotionCosThreshold) {
        return 0.f;
    }
    return std::min(1.f, (cos_sim - kSameMotionCosThreshold) / (1.f - kSameMotionCosThreshold));
}

float sizeChangePenalty(float prev_area, float cur_area) {
    if (prev_area <= 1.f || cur_area <= 1.f) {
        return 0.f;
    }
    const float ratio = cur_area / prev_area;
    if (ratio >= 0.5f && ratio <= 2.f) {
        return 0.f;
    }
    return 0.18f;
}

}  // namespace

HandHeldFrameSample detectHandHeldOnFrame(const AppConfig& cfg, const Rect2f& hand_box,
                                          const std::vector<ItemDetection>& items,
                                          HandHeldMotionState* motion) {
    HandHeldFrameSample out;
    if (hand_box.width() <= 1.f || hand_box.height() <= 1.f) {
        return out;
    }

    const Rect2f expanded = expandRect(hand_box, cfg.hand_held_box_expand);
    const float min_score = cfg.hand_held_min_item_score;
    const float min_iou = cfg.hand_held_min_iou;
    const float held_thresh = cfg.hand_held_score_threshold;

    float best_contact = 0.f;
    Rect2f best_item_box{};
    bool found_item = false;

    float best_overlap_score = 0.f;
    float best_distance_score = 0.f;
    float best_temporal_score = 0.f;
    float best_persistence_score = 0.f;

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
        float same_motion = 0.f;
        float size_penalty = 0.f;
        if (motion && motion->has_prev) {
            same_motion = sameMotionScore(motion->prev_hand_box, hand_box, motion->prev_item_box,
                                          it.box);
            size_penalty = sizeChangePenalty(motion->prev_item_area, it.box.area());
        }
        const float overlap_score = 0.55f * iou_score + 0.45f * center_score;
        const float persistence_score = 1.f - size_penalty;
        const float held_score = 0.25f * it.score + 0.20f * overlap_score + 0.15f * dist_score +
                                 0.20f * same_motion + 0.10f * persistence_score -
                                 size_penalty * 0.10f;
        if (held_score > best_contact) {
            best_contact = held_score;
            out.dominant_class = it.class_name;
            out.best_score = it.score;
            out.held_score = std::max(0.f, held_score);
            out.overlap_score = overlap_score;
            out.distance_score = dist_score;
            out.same_motion_score = same_motion;
            out.object_persistence_score = persistence_score;
            best_item_box = it.box;
            found_item = true;
        }
    }

    if (motion) {
        if (found_item) {
            motion->near_hand_streak =
                std::min(32, motion->near_hand_streak + 1);
            motion->occlusion_active = false;
            motion->prev_item_box = best_item_box;
            motion->prev_item_area = best_item_box.area();
        } else if (motion->near_hand_streak >= 2) {
            motion->occlusion_active = true;
            out.occlusion_flag = true;
            out.dominant_class = motion->prev_item_box.width() > 1.f ? out.dominant_class : "unknown";
            best_contact = std::max(best_contact, kOcclusionHeldScore);
            out.held_score = kOcclusionHeldScore;
        } else {
            motion->near_hand_streak = 0;
            motion->occlusion_active = false;
        }
        motion->prev_hand_box = hand_box;
        motion->has_prev = true;
    }

    if (motion && motion->near_hand_streak > 1) {
        const float bonus = kNearHandStreakBonus *
                             static_cast<float>(std::min(motion->near_hand_streak, 6));
        best_contact += bonus;
        out.temporal_near_hand_score = std::min(1.f, bonus);
        out.near_hand_streak = motion->near_hand_streak;
    }

    out.contact_score = std::min(1.f, std::max(0.f, best_contact));

    if (out.occlusion_flag) {
        out.contact_state = HandContactState::Occluded;
        out.contact_confidence = std::max(out.contact_score, kOcclusionHeldScore);
    } else if (out.contact_score >= held_thresh) {
        out.contact_state = HandContactState::Contact;
        out.contact_confidence = out.contact_score;
    } else if (out.contact_score >= cfg.hand_held_min_iou * 2.5f || out.near_hand_streak > 0) {
        out.contact_state = HandContactState::Near;
        out.contact_confidence = out.contact_score;
    } else {
        out.contact_state = HandContactState::None;
        out.contact_confidence = out.contact_score;
    }

    out.holding = out.contact_state == HandContactState::Contact ||
                  out.contact_state == HandContactState::Occluded;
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
