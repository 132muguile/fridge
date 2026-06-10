#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace fridge {

enum class InteractionFrameType : uint8_t {
    PreEnter = 0,
    Enter,
    DeepInside,
    Leave,
    PostLeave,
    Closed,
};

const char* interactionFrameTypeName(InteractionFrameType type);
/** Snapshot tag prefix, e.g. evidence_enter → full tag "evidence_enter". */
const char* interactionFrameTypeTag(InteractionFrameType type);
bool parseInteractionEvidenceTag(const std::string& tag, InteractionFrameType& out_type);

struct InteractionEvidenceFrame {
    InteractionFrameType type = InteractionFrameType::PreEnter;
    int64_t timestamp_ms = 0;
    Rect2f hand_box{};
    int hand_track_id = -1;
    cv::Mat bgr;
    std::vector<ItemDetection> items;
    bool infer_pending = true;
    bool infer_submitted = false;
};

/**
 * Session-scoped interaction-time evidence: cache frames at ~50ms, capture key FSM
 * moments, batch item infer after hand leave. Does not run item model every cache tick.
 */
class InteractionEvidenceBuffer {
public:
    explicit InteractionEvidenceBuffer(const AppConfig& cfg);

    void reset(int session_id = 0);
    int sessionId() const { return session_id_; }

    /** Ring cache during hand activity (image only, no infer). */
    void tickRing(int64_t timestamp_ms, const cv::Mat& frame, const Rect2f& hand_box,
                  int hand_track_id);

    void captureKeyFrame(InteractionFrameType type, int64_t timestamp_ms, const cv::Mat& frame,
                         const Rect2f& hand_box, int hand_track_id);

    void schedulePostLeave(int64_t due_ms);
    bool consumePostLeaveDue(int64_t timestamp_ms, const cv::Mat& frame, const Rect2f& hand_box,
                             int hand_track_id);

    /** Key frames still needing item infer (cap = batch_infer_max). */
    std::vector<const InteractionEvidenceFrame*> pendingInferFrames() const;

    bool markInferSubmitted(InteractionFrameType type);
    void applyInferResult(InteractionFrameType type, std::vector<ItemDetection> items);

    bool allKeyInferred() const;
    int pendingInferCount() const;

    /** Weak auxiliary shelf snapshot from interaction key frames (vote, not inventory). */
    std::vector<ItemDetection> aggregateDuringItems() const;

    const std::vector<InteractionEvidenceFrame>& keyFrames() const { return key_frames_; }

private:
    cv::Mat storeFrame(const cv::Mat& frame) const;
    InteractionEvidenceFrame* findKeyFrame(InteractionFrameType type);
    const InteractionEvidenceFrame* findKeyFrame(InteractionFrameType type) const;
    void pushRing(int64_t timestamp_ms, cv::Mat bgr, const Rect2f& hand_box, int hand_track_id);
    std::optional<InteractionEvidenceFrame> popPreEnterFromRing();

    AppConfig cfg_;
    int session_id_ = 0;
    int64_t last_ring_ms_ = 0;
    int64_t post_leave_due_ms_ = 0;
    bool deep_inside_captured_ = false;

    struct RingSlot {
        int64_t timestamp_ms = 0;
        Rect2f hand_box{};
        int hand_track_id = -1;
        cv::Mat bgr;
    };
    std::deque<RingSlot> ring_;

    std::vector<InteractionEvidenceFrame> key_frames_;
};

}  // namespace fridge
