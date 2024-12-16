#pragma once

#include <functional>
#include <memory>

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/event/event_gate.hpp"
#include "fridge/gesture/gesture_recognizer.hpp"
#include "fridge/gesture/hand_tracker.hpp"
#include "fridge/gesture/track_interaction_fsm.hpp"
#include "fridge/perception/host_stream_publisher.hpp"
#include "fridge/perception/http_mjpeg_server.hpp"
#include "fridge/perception/iframe_source.hpp"
#include "fridge/vision/async_hand_detector.hpp"
#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/vision/hand_box_filter.hpp"

namespace fridge {

using EventCallback = std::function<void(const FridgeEvent&)>;

class GestureApp {
public:
    explicit GestureApp(AppConfig cfg);

    bool init();
    void setEventCallback(EventCallback cb);
    bool runOnce(cv::Mat& vis_frame);
    void shutdown();

private:
    std::unique_ptr<IFrameSource> createSource();

    AppConfig cfg_;
    std::unique_ptr<IFrameSource> source_;
    AsyncHandDetector async_detector_;
    HandTracker tracker_;
    GestureRecognizer recognizer_;
    TrackInteractionFsm interaction_fsm_;
    EventGate gate_;
    EventCallback on_event_;
    void pushStream(const cv::Mat& frame);
    float roiMotionScore(const cv::Mat& frame);
    bool shouldSubmitInfer(const cv::Mat& frame);

    RoiMotionState motion_state_;

    HostStreamPublisher udp_stream_;
    HttpMjpegServer http_stream_;
    bool use_http_stream_ = false;
    int submit_counter_ = 0;
    int infer_frame_count_ = 0;
    std::vector<HandTrack> cached_tracks_;
    std::string last_event_text_;
    int effective_infer_stride_ = 5;
    float last_motion_score_ = 0.f;
    std::string last_rknn_submit_tag_;
    uint64_t last_consumed_seq_ = 0;

    std::vector<HandDetection> last_det_high_;
    std::vector<HandDetection> last_mapped_high_;
    InteractionFsmState last_fsm_state_ = InteractionFsmState::Idle;
    HandZone last_hud_zone_ = HandZone::Unknown;
    int last_hud_track_id_ = -1;
    void emitFsmEvent(const TrackInteractionUpdate& fsm_out, int64_t timestamp_ms,
                      const HandTrack* hand);
    std::vector<HandDetection> last_raw_decode_;
    std::vector<HandDetection> debug_raw_high_;
    std::vector<HandDetection> debug_roi_high_;
    std::vector<HandDetection> debug_sanity_high_;
    DetectFramePrep debug_prep_;
    uint64_t debug_prep_seq_ = 0;

    int last_post_raw_ = -1;
    int last_post_roi_ = -1;
    int last_post_sanity_ = -1;
    bool shouldLogPost(int raw_high, int after_roi, int after_sanity) const;
};

}  // namespace fridge
