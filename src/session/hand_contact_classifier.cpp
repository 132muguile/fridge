#include "fridge/session/hand_contact_classifier.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {

namespace {

constexpr float kSameMotionCosThreshold = 0.55f;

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

float sizeRatioPenalty(float prev_area, float cur_area) {
    if (prev_area <= 1.f || cur_area <= 1.f) {
        return 0.f;
    }
    const float ratio = cur_area / prev_area;
    if (ratio >= 0.45f && ratio <= 2.2f) {
        return 0.f;
    }
    return 0.15f;
}

}  // namespace

const char* handContactStateName(HandContactState state) {
    switch (state) {
        case HandContactState::None:
            return "none";
        case HandContactState::Near:
            return "near";
        case HandContactState::Contact:
            return "contact";
        case HandContactState::Occluded:
            return "occluded";
        default:
            return "unknown";
    }
}

HandContactResult classifyHandContact(const AppConfig& cfg, const Rect2f& hand_box,
                                      const std::vector<ItemDetection>& items,
                                      HandHeldMotionState* motion) {
    HandContactResult out;
    if (hand_box.width() <= 1.f || hand_box.height() <= 1.f) {
        return out;
    }

    const Rect2f expanded = expandRect(hand_box, cfg.hand_held_box_expand);
    const float min_score = cfg.hand_held_min_item_score;
    const float min_iou = cfg.hand_held_min_iou;

    float best_score = 0.f;
    Rect2f best_item{};
    bool found = false;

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
        float motion_score = 0.f;
        float size_penalty = 0.f;
        if (motion && motion->has_prev) {
            motion_score = sameMotionScore(motion->prev_hand_box, hand_box, motion->prev_item_box,
                                           it.box);
            size_penalty = sizeRatioPenalty(motion->prev_item_area, it.box.area());
        }

        const float feat_iou = 0.28f * iou_score + 0.22f * center_score + 0.18f * it.score +
                               0.17f * motion_score + 0.15f * std::min(1.f, iou * 2.f);
        const float score = std::max(0.f, feat_iou - size_penalty);
        if (score > best_score) {
            best_score = score;
            best_item = it.box;
            out.linked_class = it.class_name;
            out.same_motion_score = motion_score;
            found = true;
        }
    }

    if (motion) {
        if (found) {
            motion->near_hand_streak = std::min(32, motion->near_hand_streak + 1);
            motion->occlusion_active = false;
            motion->prev_item_box = best_item;
            motion->prev_item_area = best_item.area();
        } else if (motion->near_hand_streak >= 2) {
            motion->occlusion_active = true;
            found = true;
            best_score = std::max(best_score, cfg.hand_held_score_threshold * 0.95f);
        } else {
            motion->near_hand_streak = 0;
            motion->occlusion_active = false;
        }
        motion->prev_hand_box = hand_box;
        motion->has_prev = true;
        out.near_hand_streak = motion->near_hand_streak;
    }

    const float near_thresh = cfg.hand_held_min_iou * 2.5f;
    const float contact_thresh = cfg.hand_held_score_threshold;

    if (motion && motion->occlusion_active) {
        out.state = HandContactState::Occluded;
        out.confidence = std::min(0.75f, best_score);
    } else if (best_score >= contact_thresh) {
        out.state = HandContactState::Contact;
        out.confidence = std::min(1.f, best_score);
        if (motion && motion->near_hand_streak >= 3) {
            out.confidence = std::min(1.f, out.confidence + 0.06f);
        }
    } else if (best_score >= near_thresh || (motion && motion->near_hand_streak >= 1)) {
        out.state = HandContactState::Near;
        out.confidence = std::max(near_thresh, best_score);
    } else {
        out.state = HandContactState::None;
        out.confidence = best_score;
    }

    return out;
}

}  // namespace fridge
