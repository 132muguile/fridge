#include "fridge/session/interaction_evidence_buffer.hpp"

#include "fridge/core/types.hpp"
#include "fridge/inventory/item_diff.hpp"

#include <algorithm>
#include <iostream>

#include <opencv2/imgproc.hpp>

namespace fridge {

const char* interactionFrameTypeName(InteractionFrameType type) {
    switch (type) {
        case InteractionFrameType::PreEnter:
            return "pre_enter";
        case InteractionFrameType::Enter:
            return "enter";
        case InteractionFrameType::DeepInside:
            return "deep_inside";
        case InteractionFrameType::Leave:
            return "leave";
        case InteractionFrameType::PostLeave:
            return "post_leave";
        case InteractionFrameType::Closed:
            return "closed";
        default:
            return "unknown";
    }
}

const char* interactionFrameTypeTag(InteractionFrameType type) {
    switch (type) {
        case InteractionFrameType::PreEnter:
            return "evidence_pre_enter";
        case InteractionFrameType::Enter:
            return "evidence_enter";
        case InteractionFrameType::DeepInside:
            return "evidence_inside";
        case InteractionFrameType::Leave:
            return "evidence_leave";
        case InteractionFrameType::PostLeave:
            return "evidence_post_leave";
        case InteractionFrameType::Closed:
            return "evidence_closed";
        default:
            return "evidence_unknown";
    }
}

bool parseInteractionEvidenceTag(const std::string& tag, InteractionFrameType& out_type) {
    if (tag == "evidence_pre_enter") {
        out_type = InteractionFrameType::PreEnter;
        return true;
    }
    if (tag == "evidence_enter") {
        out_type = InteractionFrameType::Enter;
        return true;
    }
    if (tag == "evidence_inside") {
        out_type = InteractionFrameType::DeepInside;
        return true;
    }
    if (tag == "evidence_leave") {
        out_type = InteractionFrameType::Leave;
        return true;
    }
    if (tag == "evidence_post_leave") {
        out_type = InteractionFrameType::PostLeave;
        return true;
    }
    if (tag == "evidence_closed") {
        out_type = InteractionFrameType::Closed;
        return true;
    }
    return false;
}

InteractionEvidenceBuffer::InteractionEvidenceBuffer(const AppConfig& cfg) : cfg_(cfg) {}

void InteractionEvidenceBuffer::reset(int session_id) {
    session_id_ = session_id;
    last_ring_ms_ = 0;
    post_leave_due_ms_ = 0;
    deep_inside_captured_ = false;
    ring_.clear();
    key_frames_.clear();
}

cv::Mat InteractionEvidenceBuffer::storeFrame(const cv::Mat& frame) const {
    if (frame.empty()) {
        return {};
    }
    const int max_w = std::max(320, cfg_.item_detect_max_width);
    if (frame.cols <= max_w) {
        return frame.clone();
    }
    const int dst_w = max_w;
    const int dst_h =
        std::max(1, static_cast<int>(std::round(static_cast<double>(frame.rows) * dst_w /
                                                  static_cast<double>(frame.cols))));
    cv::Mat out;
    cv::resize(frame, out, cv::Size(dst_w, dst_h), 0, 0, cv::INTER_AREA);
    return out;
}

void InteractionEvidenceBuffer::pushRing(int64_t timestamp_ms, cv::Mat bgr,
                                         const Rect2f& hand_box, int hand_track_id) {
    if (bgr.empty()) {
        return;
    }
    const size_t cap =
        static_cast<size_t>(std::max(4, cfg_.interaction_evidence_ring_capacity));
    RingSlot slot;
    slot.timestamp_ms = timestamp_ms;
    slot.hand_box = hand_box;
    slot.hand_track_id = hand_track_id;
    slot.bgr = std::move(bgr);
    ring_.push_back(std::move(slot));
    while (ring_.size() > cap) {
        ring_.pop_front();
    }
}

std::optional<InteractionEvidenceFrame> InteractionEvidenceBuffer::popPreEnterFromRing() {
    if (ring_.empty()) {
        return std::nullopt;
    }
    const RingSlot& slot = ring_.front();
    InteractionEvidenceFrame frame;
    frame.type = InteractionFrameType::PreEnter;
    frame.timestamp_ms = slot.timestamp_ms;
    frame.hand_box = slot.hand_box;
    frame.hand_track_id = slot.hand_track_id;
    frame.bgr = slot.bgr.clone();
    frame.infer_pending = true;
    return frame;
}

void InteractionEvidenceBuffer::tickRing(int64_t timestamp_ms, const cv::Mat& frame,
                                         const Rect2f& hand_box, int hand_track_id) {
    if (!cfg_.interaction_evidence_enabled || frame.empty()) {
        return;
    }
    const int interval = std::max(20, cfg_.interaction_evidence_cache_ms);
    if (last_ring_ms_ != 0 && timestamp_ms - last_ring_ms_ < interval) {
        return;
    }
    last_ring_ms_ = timestamp_ms;
    pushRing(timestamp_ms, storeFrame(frame), hand_box, hand_track_id);
}

void InteractionEvidenceBuffer::captureKeyFrame(InteractionFrameType type, int64_t timestamp_ms,
                                                const cv::Mat& frame, const Rect2f& hand_box,
                                                int hand_track_id) {
    if (!cfg_.interaction_evidence_enabled || frame.empty()) {
        return;
    }
    if (findKeyFrame(type)) {
        return;
    }

    InteractionEvidenceFrame key;
    key.type = type;
    key.timestamp_ms = timestamp_ms;
    key.hand_box = hand_box;
    key.hand_track_id = hand_track_id;
    key.infer_pending = true;
    key.infer_submitted = false;

    if (type == InteractionFrameType::PreEnter) {
        if (auto pre = popPreEnterFromRing()) {
            key = std::move(*pre);
            key.timestamp_ms = timestamp_ms;
        } else {
            key.bgr = storeFrame(frame);
        }
    } else {
        key.bgr = storeFrame(frame);
    }

    if (key.bgr.empty()) {
        return;
    }

    key_frames_.push_back(std::move(key));
    std::cout << "[interaction_evidence] capture " << interactionFrameTypeName(type)
              << " session=" << session_id_ << " ts=" << timestamp_ms << "\n";
}

void InteractionEvidenceBuffer::schedulePostLeave(int64_t due_ms) {
    post_leave_due_ms_ = due_ms;
}

bool InteractionEvidenceBuffer::consumePostLeaveDue(int64_t timestamp_ms, const cv::Mat& frame,
                                                  const Rect2f& hand_box, int hand_track_id) {
    if (post_leave_due_ms_ <= 0 || timestamp_ms < post_leave_due_ms_) {
        return false;
    }
    post_leave_due_ms_ = 0;
    captureKeyFrame(InteractionFrameType::PostLeave, timestamp_ms, frame, hand_box,
                    hand_track_id);
    return true;
}

InteractionEvidenceFrame* InteractionEvidenceBuffer::findKeyFrame(InteractionFrameType type) {
    for (auto& f : key_frames_) {
        if (f.type == type) {
            return &f;
        }
    }
    return nullptr;
}

const InteractionEvidenceFrame* InteractionEvidenceBuffer::findKeyFrame(
    InteractionFrameType type) const {
    for (const auto& f : key_frames_) {
        if (f.type == type) {
            return &f;
        }
    }
    return nullptr;
}

std::vector<const InteractionEvidenceFrame*> InteractionEvidenceBuffer::pendingInferFrames()
    const {
    std::vector<const InteractionEvidenceFrame*> out;
    const int cap = std::max(1, cfg_.interaction_evidence_batch_infer_max);
    for (const auto& f : key_frames_) {
        if (f.infer_pending && !f.infer_submitted && !f.bgr.empty()) {
            out.push_back(&f);
            if (static_cast<int>(out.size()) >= cap) {
                break;
            }
        }
    }
    return out;
}

bool InteractionEvidenceBuffer::markInferSubmitted(InteractionFrameType type) {
    InteractionEvidenceFrame* f = findKeyFrame(type);
    if (!f || f->infer_submitted) {
        return false;
    }
    f->infer_submitted = true;
    return true;
}

void InteractionEvidenceBuffer::applyInferResult(InteractionFrameType type,
                                                 std::vector<ItemDetection> items) {
    InteractionEvidenceFrame* f = findKeyFrame(type);
    if (!f) {
        return;
    }
    f->items = std::move(items);
    f->infer_pending = false;
    f->infer_submitted = false;
    std::cout << "[interaction_evidence] infer " << interactionFrameTypeName(type)
              << " items=" << f->items.size() << " session=" << session_id_ << "\n";
}

bool InteractionEvidenceBuffer::allKeyInferred() const {
    if (key_frames_.empty()) {
        return true;
    }
    for (const auto& f : key_frames_) {
        if (f.infer_pending) {
            return false;
        }
    }
    return true;
}

int InteractionEvidenceBuffer::pendingInferCount() const {
    int n = 0;
    for (const auto& f : key_frames_) {
        if (f.infer_pending && !f.bgr.empty()) {
            ++n;
        }
    }
    return n;
}

std::vector<ItemDetection> InteractionEvidenceBuffer::aggregateDuringItems() const {
    std::vector<ItemDetection> pool;
    for (const auto& f : key_frames_) {
        if (f.type == InteractionFrameType::PreEnter ||
            f.type == InteractionFrameType::Closed) {
            continue;
        }
        for (const auto& it : f.items) {
            pool.push_back(it);
        }
    }
    if (pool.empty()) {
        return {};
    }

    std::vector<ItemDetection> stable;
    stable.push_back(pool.front());
    const float iou_thresh = cfg_.item_diff_iou_thresh;
    for (size_t i = 1; i < pool.size(); ++i) {
        bool merged = false;
        for (auto& s : stable) {
            if (sanitizeItemClass(s.class_name) == sanitizeItemClass(pool[i].class_name) &&
                rectIou(s.box, pool[i].box) >= iou_thresh) {
                s.score = std::max(s.score, pool[i].score);
                merged = true;
                break;
            }
        }
        if (!merged) {
            stable.push_back(pool[i]);
        }
    }
    return stable;
}

}  // namespace fridge
