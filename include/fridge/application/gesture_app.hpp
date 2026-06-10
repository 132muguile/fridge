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
#include "fridge/perception/door_sensor.hpp"
#include "fridge/inventory/inventory_store.hpp"
#include "fridge/inventory/review_queue.hpp"
#include "fridge/application/session_replay.hpp"
#include "fridge/session/interaction_orchestrator.hpp"
#include "fridge/session/item_scan_scheduler.hpp"
#include "fridge/session/session_controller.hpp"
#include "fridge/vision/async_item_detector.hpp"
#include "fridge/gesture/roi_geometry.hpp"
#include "fridge/session/session_event_fusion.hpp"
#include "fridge/session/interaction_evidence_buffer.hpp"
#include "fridge/vision/async_hand_detector.hpp"
#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/vision/hand_box_filter.hpp"
#include "fridge/vision/item_track_stabilizer.hpp"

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
    DoorSensor door_sensor_;
    SessionController session_;
    InventoryStore inventory_;
    ReviewQueue review_queue_;
    SessionReplayWriter session_replay_;
    InteractionOrchestrator interaction_;
    SessionEventFusion session_fusion_;
    ItemScanScheduler item_scan_scheduler_;
    AsyncItemDetector async_item_detector_;
    ItemTrackStabilizer item_stabilizer_;
    EventCallback on_event_;
    void pushStream(const cv::Mat& frame);
    float roiMotionScore(const cv::Mat& frame);
    bool shouldSubmitInfer(const cv::Mat& frame);
    bool handInferBoostActive() const;
    void submitHandDetectFrame(const cv::Mat& frame);
    void applyQualityPreset(const std::string& preset_id);
    void pollHttpCommands();
    bool applyReviewAction(int entry_id, const std::string& action);

    RoiMotionState motion_state_;

    HostStreamPublisher udp_stream_;
    HttpMjpegServer http_stream_;
    bool use_http_stream_ = false;
    int submit_counter_ = 0;
    int infer_frame_count_ = 0;
    std::vector<HandTrack> cached_tracks_;
    std::string last_event_text_;
    std::string stream_status_line1_;
    std::string stream_status_line2_;
    int effective_infer_stride_ = 5;
    float last_motion_score_ = 0.f;
    std::string last_rknn_submit_tag_;
    uint64_t last_consumed_seq_ = 0;

    std::vector<HandDetection> last_det_high_;
    std::vector<HandDetection> last_mapped_high_;
    InteractionFsmState last_fsm_state_ = InteractionFsmState::Idle;
    HandZone last_hud_zone_ = HandZone::Unknown;
    int last_hud_track_id_ = -1;
    int64_t pending_door_close_ts_ = 0;
    void emitFsmEvent(const TrackInteractionUpdate& fsm_out, int64_t timestamp_ms,
                      const HandTrack* hand, const cv::Mat& frame);
    void pollDoorAndSession(int64_t timestamp_ms);
    void emitFridgeEvent(FridgeEventType type, int64_t timestamp_ms, const std::string& reason = {},
                         int session_id = -1);
    void resetInteractionOnDoorClose();
    void processPendingDoorClose(int64_t timestamp_ms, int frame_w, int frame_h);
    void runItemDetectionWhileClosed(const cv::Mat& frame, const FrameMeta& meta,
                                     const SessionGate& sg);
    void maybeSyncInventoryFromClosedMonitor(const FrameMeta& meta);
    void pollItemDetectResults(const cv::Mat& frame);
    void submitItemInferenceIfDue(const cv::Mat& frame, const FrameMeta& meta,
                                  const SessionGate& sg);
    void runInteractionPipeline(const cv::Mat& frame, const FrameMeta& meta);
    void runTimedItemScan(const cv::Mat& frame, const FrameMeta& meta, const SessionGate& sg);
    void submitItemDetectFrame(const cv::Mat& frame);
    void syncTileSelectContext(const cv::Mat& frame);
    void markHandTouchedTileCells(const Rect2f& hand_box, int frame_w, int frame_h);
    void clearHandTouchedTileCells();
    void captureSessionReplayBefore(int session_id);
    void captureSessionReplayAfter(int session_id);
    void snapshotReviewEntryImages(int session_id, int entry_id);
    void flushPendingSessionReplayBefore();
    void flushPendingSessionReplayAfter();
    void finalizeTimedScanWindows(const FrameMeta& meta);
    void tryConfirmSessionBeforeBaseline(const FrameMeta& meta);
    void clearBeforeConfirmPending();
    void scheduleBeforeConfirm(int session_id, int64_t timestamp_ms);
    SessionGate adjustSessionGate(SessionGate sg, const FrameMeta& meta, DoorState door);
    void updatePreHandStreamStatus(DoorState door, const SessionGate& sg, int64_t timestamp_ms);
    bool doorClosedForItemScan() const;
    bool itemInferActiveNow(const SessionGate& sg, int64_t timestamp_ms) const;
    bool itemInferDeferredForHand() const;
    int resolveItemInferStride(const FrameMeta& meta) const;
    void syncHandBoostItemScheduling();
    bool processAsyncHandDetect(const cv::Mat& frame, const FrameMeta& meta);
    std::vector<HandTrack> buildHandDrawList(const FrameMeta& meta, bool new_rknn) const;
    void drawHandVisualization(cv::Mat& vis_frame, const std::vector<HandTrack>& draw_list,
                               const HandTrack* primary, bool new_rknn);
    TrackInteractionUpdate processInteractionFsm(cv::Mat& vis_frame, const FrameMeta& meta);
    void updateHandStreamHud(cv::Mat& vis_frame, const TrackInteractionUpdate& fsm_out,
                             const HandTrack* primary);
    void onInteractionRecord(InteractionRecord record);
    void applyInventoryClosure(InteractionRecord& record);
    void drawItemDetections(cv::Mat& vis_frame) const;
    void pushHttpEvent(const FridgeEvent& e);
    void updateHttpStatus(const TrackInteractionUpdate* fsm_out,
                          const SessionGate* gate_override = nullptr);
    void finalizeStreamFrame(cv::Mat& vis_frame);
    void feedHandHeldSession(const FrameMeta& meta, const TrackInteractionUpdate& fsm_out);
    void tickInteractionEvidence(const cv::Mat& frame, const FrameMeta& meta,
                                 const TrackInteractionUpdate& fsm_out);
    void drainInteractionEvidenceInfer();
    std::vector<HandDetection> last_raw_decode_;
    std::vector<HandDetection> debug_raw_high_;
    std::vector<HandDetection> debug_roi_high_;
    std::vector<HandDetection> debug_sanity_high_;
    DetectFramePrep debug_prep_;
    DetectFramePrep last_det_prep_;
    uint64_t debug_prep_seq_ = 0;

    int last_post_raw_ = -1;
    int last_post_roi_ = -1;
    int last_post_sanity_ = -1;
    int hand_zero_det_streak_ = 0;
    int64_t item_scan_ready_ms_ = 0;
    int item_infer_counter_ = 0;
    int64_t item_last_log_ms_ = 0;
    uint64_t last_item_consumed_seq_ = 0;
    SessionGate last_session_gate_{};
    int64_t last_frame_ts_ms_ = 0;
    int pending_before_confirm_session_id_ = -1;
    int64_t before_confirm_due_ms_ = 0;
    int before_confirm_retries_ = 0;
    int64_t closed_monitor_sync_ms_ = 0;
    bool suppress_closed_fusion_ = false;
    bool last_hand_infer_boost_ = false;
    bool interaction_deep_inside_captured_ = false;
    InteractionEvidenceBuffer evidence_buffer_;
    std::vector<ItemDetection> last_item_detections_;
    cv::Mat last_bgr_frame_;
    cv::Mat visual_baseline_bgr_;
    cv::Mat session_replay_before_;
    cv::Mat session_replay_after_;
    int session_replay_pair_id_ = 0;
    bool session_replay_pair_complete_ = false;
    int last_complete_replay_session_id_ = 0;
    std::vector<std::pair<int, int>> touched_tile_cells_;
    int closed_scan_count_ = 0;
    bool pending_replay_before_capture_ = false;
    int pending_replay_before_session_ = 0;
    bool pending_replay_after_capture_ = false;
    int pending_replay_after_session_ = 0;
    bool shouldLogPost(int raw_high, int after_roi, int after_sanity) const;
};

}  // namespace fridge
