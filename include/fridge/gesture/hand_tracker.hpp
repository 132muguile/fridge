#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>

#include "fridge/core/types.hpp"

namespace fridge {

struct HandTrack {
    int id = -1;
    HandDetection last;
    Rect2f smoothed_box{};
    bool has_smoothed_box = false;
    std::vector<float> cy_history;
    std::vector<float> cx_history;
    int missed_frames = 0;
    int rknn_missed = 0;
    int age_frames = 0;
    bool active = false;
    TrackQuality quality = TrackQuality::Lost;

    HandZone zone = HandZone::Unknown;
    float roi_overlap = 0.f;
    int outer_streak = 0;
    int inner_streak = 0;
    bool saw_outer = false;
    bool saw_inner = false;
    bool saw_boundary = false;
};

class HandTracker {
public:
    HandTracker(int max_missed_frames, float iou_match_thresh, float center_match_thresh,
                float detect_x_min, float detect_x_max, float detect_y_min, float detect_y_max,
                float boundary_x_min, float boundary_x_max, float boundary_y_min,
                float boundary_y_max, float inside_x_min, float inside_x_max, float inside_y_min,
                float inside_y_max, float roi_margin, float roi_overlap_min,
                bool require_roi_for_track, float roi_inside_overlap, float roi_outside_overlap,
                int zone_enter_frames,
                int zone_exit_frames, float smooth_alpha, int hold_frames, int min_display_frames,
                const std::string& visual_tracker = "corr", int visual_fail_limit = 15,
                int rknn_state_limit = 12, int rknn_show_limit = 20, int rknn_lost_limit = 30,
                float low_max_area_growth = 1.35f,                 float track_display_max_width_ratio = 0.32f,
                float track_display_max_height_ratio = 0.38f, bool track_debug_log = false,
                float spawn_min_score = 0.48f, float rknn_snap_iou_thresh = 0.40f,
                bool kalman_assoc = true);

    static bool isGestureTrusted(const HandTrack& track, int rknn_state_limit);

    std::vector<HandTrack> update(const cv::Mat& frame_bgr,
                                  const std::vector<HandDetection>& high_detections,
                                  const std::vector<HandDetection>& low_detections, int frame_w,
                                  int frame_h, bool rknn_frame = false);

    std::vector<HandTrack> visibleTracks() const;
    bool hasLiveTrack() const;

    void resetGestureState(int track_id);
    void clearAll();

private:
    enum class VisualMode { Off, Mil, Corr, Lk };

    struct BoxKalman {
        float cx = 0.f;
        float cy = 0.f;
        float vx = 0.f;
        float vy = 0.f;
        float box_w = 0.f;
        float box_h = 0.f;
        bool inited = false;
    };

    struct TrackEntry {
        HandTrack track;
        cv::Ptr<cv::Tracker> cv_tracker;
        cv::Mat corr_tpl;
        std::vector<cv::Point2f> lk_pts;
        BoxKalman kalman;
        int visual_fail = 0;
    };

    void updateZone(HandTrack& track, const Rect2f& box, int frame_w, int frame_h);
    HandZone measureZone(const Rect2f& box, int frame_w, int frame_h) const;
    void clampTrackBoxSize(HandTrack& track, int frame_w, int frame_h) const;
    void smoothBox(HandTrack& track, const Rect2f& measured);
    static float matchScore(const Rect2f& pred, const Rect2f& det, float iou_thresh,
                            float center_thresh);
    static Rect2f predictBox(const HandTrack& track, int frame_w, int frame_h);
    static float centerDistanceNorm(const Rect2f& a, const Rect2f& b);
    bool isNearAnyTrack(const Rect2f& det, int frame_w, int frame_h) const;
    void applyMeasurement(HandTrack& track, const Rect2f& box, float score, TrackQuality quality,
                          int frame_w, int frame_h, bool update_zone = true, bool snap_box = false);
    void initVisualTracker(TrackEntry& entry, const cv::Mat& frame_bgr, const Rect2f& box,
                           int frame_w, int frame_h) const;
    bool updateVisualTracker(TrackEntry& entry, const cv::Mat& frame_bgr, const cv::Mat& gray,
                             Rect2f& out_box, int frame_w, int frame_h) const;
    Rect2f kalmanPredictBox(TrackEntry& entry) const;
    void kalmanCorrect(TrackEntry& entry, const Rect2f& box) const;
    Rect2f associationPredict(const TrackEntry& entry, int frame_w, int frame_h) const;
    int findBestDetection(const TrackEntry& entry, const std::vector<HandDetection>& dets,
                          const std::vector<bool>& used, int frame_w, int frame_h) const;
    bool centerInRoi(const Rect2f& box, int frame_w, int frame_h, float margin = 0.f) const;
    bool boxOkForTrack(const Rect2f& box, int frame_w, int frame_h, float margin = -1.f) const;
    bool boxOutsideInteractionRoi(const Rect2f& box, int frame_w, int frame_h) const;
    static bool clampVisualBoxGrowth(const Rect2f& prev, Rect2f& measured, float max_area_scale);

    std::vector<std::unique_ptr<TrackEntry>> entries_;

    int next_id_ = 1;
    VisualMode visual_mode_ = VisualMode::Corr;
    int visual_fail_limit_ = 15;
    int rknn_state_limit_ = 12;
    int rknn_show_limit_ = 20;
    int rknn_lost_limit_ = 30;
    float low_max_area_growth_ = 1.35f;
    float track_display_max_width_ratio_ = 0.32f;
    float track_display_max_height_ratio_ = 0.38f;
    int max_missed_frames_;
    int hold_frames_;
    int min_display_frames_;
    float iou_match_thresh_;
    float center_match_thresh_;
    float smooth_alpha_;
    float detect_x_min_ = 0.f;
    float detect_x_max_ = 1.f;
    float detect_y_min_ = 0.f;
    float detect_y_max_ = 1.f;
    float boundary_x_min_ = 0.f;
    float boundary_x_max_ = 1.f;
    float boundary_y_min_ = 0.f;
    float boundary_y_max_ = 1.f;
    float inside_x_min_ = 0.f;
    float inside_x_max_ = 1.f;
    float inside_y_min_ = 0.f;
    float inside_y_max_ = 1.f;
    float roi_margin_ = 0.10f;
    float roi_overlap_min_ = 0.20f;
    float roi_inside_overlap_ = 0.30f;
    float roi_outside_overlap_ = 0.05f;
    int zone_enter_frames_ = 3;
    int zone_exit_frames_ = 5;
    bool require_roi_for_track_ = false;
    bool track_debug_log_ = false;
    float spawn_min_score_ = 0.48f;
    float rknn_snap_iou_thresh_ = 0.40f;
    bool kalman_assoc_ = true;
    int outside_roi_miss_limit_ = 4;
    int last_frame_w_ = 0;
    int last_frame_h_ = 0;
    cv::Mat last_gray_;
};

}  // namespace fridge
