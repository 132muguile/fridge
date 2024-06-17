#include "fridge/gesture/hand_tracker.hpp"

#include "fridge/gesture/roi_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace fridge {
namespace {

cv::Rect clampRect(const Rect2f& box, int frame_w, int frame_h) {
    int x1 = std::max(0, static_cast<int>(std::floor(box.x1)));
    int y1 = std::max(0, static_cast<int>(std::floor(box.y1)));
    int x2 = std::min(frame_w - 1, static_cast<int>(std::ceil(box.x2)));
    int y2 = std::min(frame_h - 1, static_cast<int>(std::ceil(box.y2)));
    if (x2 <= x1) {
        x2 = std::min(frame_w - 1, x1 + 1);
    }
    if (y2 <= y1) {
        y2 = std::min(frame_h - 1, y1 + 1);
    }
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

Rect2f rectToBox(const cv::Rect& r) {
    return {static_cast<float>(r.x), static_cast<float>(r.y),
            static_cast<float>(r.x + r.width), static_cast<float>(r.y + r.height)};
}

Rect2f expandBox(const Rect2f& box, float margin_ratio, int frame_w, int frame_h) {
    const float mx = box.width() * margin_ratio;
    const float my = box.height() * margin_ratio;
    Rect2f out{box.x1 - mx, box.y1 - my, box.x2 + mx, box.y2 + my};
    out.x1 = std::max(0.f, out.x1);
    out.y1 = std::max(0.f, out.y1);
    out.x2 = std::min(static_cast<float>(frame_w - 1), out.x2);
    out.y2 = std::min(static_cast<float>(frame_h - 1), out.y2);
    return out;
}

}  // namespace

HandTracker::HandTracker(int max_missed_frames, float iou_match_thresh, float center_match_thresh,
                         float detect_x_min, float detect_x_max, float detect_y_min,
                         float detect_y_max, float boundary_x_min, float boundary_x_max,
                         float boundary_y_min, float boundary_y_max, float inside_x_min,
                         float inside_x_max, float inside_y_min, float inside_y_max, float roi_margin,
                         float roi_overlap_min, bool require_roi_for_track, float roi_inside_overlap,
                         float roi_outside_overlap, int zone_enter_frames, int zone_exit_frames,
                         float smooth_alpha, int hold_frames, int min_display_frames,
                         const std::string& visual_tracker, int visual_fail_limit,
                         int rknn_state_limit, int rknn_show_limit, int rknn_lost_limit,
                         float low_max_area_growth, float track_display_max_width_ratio,
                         float track_display_max_height_ratio, bool track_debug_log,
                         float spawn_min_score, float rknn_snap_iou_thresh, bool kalman_assoc)
    : max_missed_frames_(max_missed_frames),
      hold_frames_(hold_frames),
      min_display_frames_(std::max(1, min_display_frames)),
      iou_match_thresh_(std::max(0.05f, std::min(0.95f, iou_match_thresh))),
      center_match_thresh_(std::max(0.2f, std::min(2.f, center_match_thresh))),
      smooth_alpha_(std::max(0.1f, std::min(0.95f, smooth_alpha))),
      detect_x_min_(detect_x_min),
      detect_x_max_(detect_x_max),
      detect_y_min_(detect_y_min),
      detect_y_max_(detect_y_max),
      boundary_x_min_(boundary_x_min),
      boundary_x_max_(boundary_x_max),
      boundary_y_min_(boundary_y_min),
      boundary_y_max_(boundary_y_max),
      inside_x_min_(inside_x_min),
      inside_x_max_(inside_x_max),
      inside_y_min_(inside_y_min),
      inside_y_max_(inside_y_max),
      roi_margin_(std::max(0.f, roi_margin)),
      roi_overlap_min_(std::max(0.f, std::min(1.f, roi_overlap_min))),
      roi_inside_overlap_(std::max(0.f, std::min(1.f, roi_inside_overlap))),
      roi_outside_overlap_(std::max(0.f, std::min(roi_inside_overlap, roi_outside_overlap))),
      zone_enter_frames_(std::max(1, zone_enter_frames)),
      zone_exit_frames_(std::max(1, zone_exit_frames)),
      require_roi_for_track_(require_roi_for_track),
      track_debug_log_(track_debug_log),
      visual_fail_limit_(std::max(1, visual_fail_limit)),
      rknn_state_limit_(std::max(1, rknn_state_limit)),
      rknn_show_limit_(std::max(rknn_state_limit_, rknn_show_limit)),
      rknn_lost_limit_(std::max(rknn_show_limit_, rknn_lost_limit)),
      low_max_area_growth_(std::max(1.05f, low_max_area_growth)),
      track_display_max_width_ratio_(std::max(0.12f, track_display_max_width_ratio)),
      track_display_max_height_ratio_(std::max(0.12f, track_display_max_height_ratio)),
      spawn_min_score_(std::max(0.05f, spawn_min_score)),
      rknn_snap_iou_thresh_(std::max(0.05f, std::min(0.95f, rknn_snap_iou_thresh))),
      kalman_assoc_(kalman_assoc) {
    if (visual_tracker == "off" || visual_tracker == "none" || visual_tracker == "false" ||
        visual_tracker == "0") {
        visual_mode_ = VisualMode::Off;
    } else if (visual_tracker == "mil") {
        visual_mode_ = VisualMode::Mil;
    } else if (visual_tracker == "lk" || visual_tracker == "flow" ||
               visual_tracker == "optflow") {
        visual_mode_ = VisualMode::Lk;
    } else {
        visual_mode_ = VisualMode::Corr;
    }
}

float HandTracker::centerDistanceNorm(const Rect2f& a, const Rect2f& b) {
    const float dx = a.centerX() - b.centerX();
    const float dy = a.centerY() - b.centerY();
    const float dist = std::sqrt(dx * dx + dy * dy);
    const float scale = std::sqrt(std::max(a.width(), b.width()) * std::max(a.width(), b.width()) +
                                  std::max(a.height(), b.height()) * std::max(a.height(), b.height()));
    return scale > 1e-3f ? dist / scale : dist;
}

Rect2f HandTracker::predictBox(const HandTrack& track, int frame_w, int frame_h) {
    Rect2f box = track.has_smoothed_box ? track.smoothed_box : track.last.box;
    if (track.cx_history.size() < 2 || frame_w <= 0 || frame_h <= 0) {
        return box;
    }
    const size_t n = track.cx_history.size();
    const float vx = (track.cx_history[n - 1] - track.cx_history[n - 2]) *
                     static_cast<float>(frame_w);
    const float vy = (track.cy_history[n - 1] - track.cy_history[n - 2]) *
                     static_cast<float>(frame_h);
    box.x1 += vx;
    box.y1 += vy;
    box.x2 += vx;
    box.y2 += vy;
    return box;
}

float HandTracker::matchScore(const Rect2f& pred, const Rect2f& det, float iou_thresh,
                              float center_thresh) {
    const float ov = rectIou(pred, det);
    if (ov >= iou_thresh) {
        return ov;
    }
    const float cd = centerDistanceNorm(pred, det);
    if (cd <= center_thresh) {
        return std::max(ov, 1.f - cd / center_thresh);
    }
    return 0.f;
}

void HandTracker::smoothBox(HandTrack& track, const Rect2f& measured) {
    if (!track.has_smoothed_box) {
        track.smoothed_box = measured;
        track.has_smoothed_box = true;
        return;
    }
    const float a = smooth_alpha_;
    const float b = 1.f - a;
    track.smoothed_box.x1 = a * measured.x1 + b * track.smoothed_box.x1;
    track.smoothed_box.y1 = a * measured.y1 + b * track.smoothed_box.y1;
    track.smoothed_box.x2 = a * measured.x2 + b * track.smoothed_box.x2;
    track.smoothed_box.y2 = a * measured.y2 + b * track.smoothed_box.y2;
}

HandZone HandTracker::measureZone(const Rect2f& box, int frame_w, int frame_h) const {
    if (handCenterInRoi(box, frame_w, frame_h, inside_x_min_, inside_x_max_, inside_y_min_,
                        inside_y_max_, 0.f) &&
        boxOverlapFractionInRoi(box, frame_w, frame_h, inside_x_min_, inside_x_max_, inside_y_min_,
                                inside_y_max_, 0.f) >= roi_inside_overlap_) {
        return HandZone::Inside;
    }
    if (handCenterInRoi(box, frame_w, frame_h, boundary_x_min_, boundary_x_max_, boundary_y_min_,
                        boundary_y_max_, 0.f)) {
        return HandZone::Boundary;
    }
    return HandZone::Outside;
}

void HandTracker::updateZone(HandTrack& track, const Rect2f& box, int frame_w, int frame_h) {
    const HandZone measured = measureZone(box, frame_w, frame_h);
    if (measured == HandZone::Inside) {
        track.roi_overlap = boxOverlapFractionInRoi(box, frame_w, frame_h, inside_x_min_,
                                                    inside_x_max_, inside_y_min_, inside_y_max_, 0.f);
    } else {
        track.roi_overlap = boxOverlapFractionInRoi(box, frame_w, frame_h, detect_x_min_,
                                                    detect_x_max_, detect_y_min_, detect_y_max_,
                                                    roi_margin_);
    }
    if (measured == HandZone::Boundary) {
        track.saw_boundary = true;
    }

    const bool was_inside = track.zone == HandZone::Inside;
    if (!was_inside) {
        if (measured == HandZone::Inside) {
            track.inner_streak += 1;
            track.outer_streak = 0;
        } else {
            track.inner_streak = 0;
            track.outer_streak =
                measured == HandZone::Outside ? track.outer_streak + 1 : 0;
        }
        if (track.inner_streak >= zone_enter_frames_) {
            track.zone = HandZone::Inside;
            track.saw_inner = true;
            track.outer_streak = 0;
        } else if (measured == HandZone::Boundary) {
            track.zone = HandZone::Boundary;
        } else {
            track.zone = HandZone::Outside;
            if (measured == HandZone::Outside) {
                track.saw_outer = true;
            }
        }
        return;
    }

    if (measured != HandZone::Inside) {
        track.outer_streak += 1;
        track.inner_streak = 0;
    } else {
        track.outer_streak = 0;
        track.inner_streak += 1;
    }
    if (track.outer_streak >= zone_exit_frames_) {
        track.zone = measured == HandZone::Boundary ? HandZone::Boundary : HandZone::Outside;
        if (track.zone == HandZone::Outside) {
            track.saw_outer = true;
        }
        track.inner_streak = 0;
    }
}

void HandTracker::clampTrackBoxSize(HandTrack& track, int frame_w, int frame_h) const {
    if (!track.has_smoothed_box) {
        return;
    }
    clampBoxMaxSize(track.smoothed_box, frame_w, frame_h, track_display_max_width_ratio_,
                    track_display_max_height_ratio_);
    track.last.box = track.smoothed_box;
}

bool HandTracker::centerInRoi(const Rect2f& box, int frame_w, int frame_h, float margin) const {
    if (frame_w <= 0 || frame_h <= 0) {
        return false;
    }
    const float m = margin >= 0.f ? margin : roi_margin_;
    return boxOverlapFractionInRoi(box, frame_w, frame_h, detect_x_min_, detect_x_max_, detect_y_min_,
                                   detect_y_max_, m) >= roi_overlap_min_;
}

bool HandTracker::boxOkForTrack(const Rect2f& box, int frame_w, int frame_h, float margin) const {
    if (!require_roi_for_track_) {
        return true;
    }
    return centerInRoi(box, frame_w, frame_h, margin);
}

bool HandTracker::boxOutsideInteractionRoi(const Rect2f& box, int frame_w, int frame_h) const {
    if (frame_w <= 0 || frame_h <= 0) {
        return true;
    }
    if (!handCenterInRoi(box, frame_w, frame_h, detect_x_min_, detect_x_max_, detect_y_min_,
                         detect_y_max_, roi_margin_)) {
        return true;
    }
    return boxOverlapFractionInRoi(box, frame_w, frame_h, detect_x_min_, detect_x_max_,
                                   detect_y_min_, detect_y_max_, roi_margin_) <=
           roi_outside_overlap_;
}

bool HandTracker::clampVisualBoxGrowth(const Rect2f& prev, Rect2f& measured, float max_area_scale) {
    if (prev.area() <= 1.f) {
        return true;
    }
    const float scale = std::max(1.05f, max_area_scale);
    if (measured.area() <= prev.area() * scale) {
        return true;
    }
    const float ratio = std::sqrt((prev.area() * scale) / measured.area());
    const float cx = measured.centerX();
    const float cy = measured.centerY();
    const float hw = measured.width() * 0.5f * ratio;
    const float hh = measured.height() * 0.5f * ratio;
    measured = {cx - hw, cy - hh, cx + hw, cy + hh};
    return true;
}

void HandTracker::applyMeasurement(HandTrack& track, const Rect2f& box, float score,
                                   TrackQuality quality, int frame_w, int frame_h,
                                   bool update_zone, bool snap_box) {
    track.last.score = score;
    track.quality = quality;
    track.active = quality != TrackQuality::Lost && quality != TrackQuality::Stale;
    if (snap_box) {
        track.smoothed_box = box;
        track.has_smoothed_box = true;
    } else {
        smoothBox(track, box);
    }
    track.last.box = track.smoothed_box;
    if (quality == TrackQuality::Detected || quality == TrackQuality::Tracked) {
        track.missed_frames = 0;
    }
    if (!update_zone) {
        return;
    }
    const float nx = track.smoothed_box.centerX() / static_cast<float>(frame_w);
    const float ny = track.smoothed_box.centerY() / static_cast<float>(frame_h);
    track.cx_history.push_back(nx);
    track.cy_history.push_back(ny);
    if (track.cx_history.size() > 64) {
        track.cx_history.erase(track.cx_history.begin());
        track.cy_history.erase(track.cy_history.begin());
    }
    updateZone(track, track.smoothed_box, frame_w, frame_h);
    clampTrackBoxSize(track, frame_w, frame_h);
}

bool HandTracker::isGestureTrusted(const HandTrack& track, int rknn_state_limit) {
    if (track.rknn_missed > rknn_state_limit) {
        return false;
    }
    return track.quality == TrackQuality::Detected || track.quality == TrackQuality::Tracked;
}

void HandTracker::kalmanCorrect(TrackEntry& entry, const Rect2f& box) const {
    auto& k = entry.kalman;
    const float cx = box.centerX();
    const float cy = box.centerY();
    if (!k.inited) {
        k.cx = cx;
        k.cy = cy;
        k.vx = 0.f;
        k.vy = 0.f;
        k.box_w = std::max(16.f, box.width());
        k.box_h = std::max(16.f, box.height());
        k.inited = true;
        return;
    }
    k.vx = 0.65f * k.vx + 0.35f * (cx - k.cx);
    k.vy = 0.65f * k.vy + 0.35f * (cy - k.cy);
    k.cx = cx;
    k.cy = cy;
    k.box_w = 0.8f * k.box_w + 0.2f * box.width();
    k.box_h = 0.8f * k.box_h + 0.2f * box.height();
}

Rect2f HandTracker::kalmanPredictBox(TrackEntry& entry) const {
    const auto& k = entry.kalman;
    if (!k.inited) {
        return entry.track.has_smoothed_box ? entry.track.smoothed_box : entry.track.last.box;
    }
    const float cx = k.cx + k.vx;
    const float cy = k.cy + k.vy;
    return {cx - k.box_w * 0.5f, cy - k.box_h * 0.5f, cx + k.box_w * 0.5f, cy + k.box_h * 0.5f};
}

void HandTracker::resetGestureState(int track_id) {
    for (auto& entry : entries_) {
        if (entry->track.id == track_id) {
            entry->track.saw_outer = false;
            entry->track.saw_inner = false;
            entry->track.saw_boundary = false;
            entry->track.outer_streak = 0;
            entry->track.inner_streak = 0;
            entry->track.zone = HandZone::Unknown;
            break;
        }
    }
}

void HandTracker::clearAll() {
    entries_.clear();
    next_id_ = 1;
}

bool HandTracker::isNearAnyTrack(const Rect2f& det, int frame_w, int frame_h) const {
    for (const auto& entry : entries_) {
        const Rect2f pred = associationPredict(*entry, frame_w, frame_h);
        if (matchScore(pred, det, iou_match_thresh_, center_match_thresh_) > 0.f) {
            return true;
        }
    }
    return false;
}

void HandTracker::initVisualTracker(TrackEntry& entry, const cv::Mat& frame_bgr, const Rect2f& box,
                                    int frame_w, int frame_h) const {
    entry.cv_tracker.release();
    entry.corr_tpl.release();
    entry.lk_pts.clear();
    entry.visual_fail = 0;

    if (visual_mode_ == VisualMode::Off || frame_bgr.empty()) {
        return;
    }

    const cv::Rect rect = clampRect(box, frame_w, frame_h);
    if (rect.width < 16 || rect.height < 16) {
        return;
    }

    if (visual_mode_ == VisualMode::Mil) {
        entry.cv_tracker = cv::TrackerMIL::create();
        if (entry.cv_tracker) {
            entry.cv_tracker->init(frame_bgr, rect);
        }
        return;
    }

    if (visual_mode_ == VisualMode::Lk) {
        cv::Mat gray;
        cv::cvtColor(frame_bgr, gray, cv::COLOR_BGR2GRAY);
        const float cx = box.centerX();
        const float cy = box.centerY();
        entry.lk_pts = {
            {box.x1, box.y1},
            {box.x2, box.y1},
            {box.x2, box.y2},
            {box.x1, box.y2},
            {cx, cy},
        };
        return;
    }

    cv::Mat gray;
    cv::cvtColor(frame_bgr, gray, cv::COLOR_BGR2GRAY);
    entry.corr_tpl = gray(rect).clone();
}

bool HandTracker::updateVisualTracker(TrackEntry& entry, const cv::Mat& frame_bgr,
                                      const cv::Mat& gray, Rect2f& out_box, int frame_w,
                                      int frame_h) const {
    if (visual_mode_ == VisualMode::Off) {
        return false;
    }

    if (visual_mode_ == VisualMode::Lk && !gray.empty() && !last_gray_.empty() &&
        last_gray_.size() == gray.size() && !entry.lk_pts.empty()) {
        std::vector<cv::Point2f> next_pts;
        std::vector<uchar> status;
        std::vector<float> err;
        cv::calcOpticalFlowPyrLK(last_gray_, gray, entry.lk_pts, next_pts, status, err,
                                 cv::Size(15, 15), 2);
        std::vector<cv::Point2f> good;
        good.reserve(next_pts.size());
        for (size_t i = 0; i < next_pts.size(); ++i) {
            if (i < status.size() && status[i]) {
                good.push_back(next_pts[i]);
            }
        }
        if (good.size() < 3) {
            return false;
        }
        float min_x = good[0].x;
        float min_y = good[0].y;
        float max_x = good[0].x;
        float max_y = good[0].y;
        for (const auto& p : good) {
            min_x = std::min(min_x, p.x);
            min_y = std::min(min_y, p.y);
            max_x = std::max(max_x, p.x);
            max_y = std::max(max_y, p.y);
        }
        out_box = {min_x, min_y, max_x, max_y};
        entry.lk_pts = std::move(good);
        return true;
    }

    if (visual_mode_ == VisualMode::Mil && entry.cv_tracker && !frame_bgr.empty()) {
        cv::Rect rect;
        if (!entry.cv_tracker->update(frame_bgr, rect)) {
            return false;
        }
        out_box = rectToBox(rect);
        return true;
    }

    if (gray.empty() || entry.corr_tpl.empty() || !entry.track.has_smoothed_box) {
        return false;
    }

    const Rect2f search = expandBox(entry.track.smoothed_box, 0.6f, frame_w, frame_h);
    const cv::Rect srect = clampRect(search, frame_w, frame_h);
    if (srect.width < entry.corr_tpl.cols + 2 || srect.height < entry.corr_tpl.rows + 2) {
        return false;
    }

    cv::Mat patch = gray(srect);
    cv::Mat response;
    cv::matchTemplate(patch, entry.corr_tpl, response, cv::TM_CCOEFF_NORMED);
    double max_val = 0.0;
    cv::Point max_loc;
    cv::minMaxLoc(response, nullptr, &max_val, nullptr, &max_loc);
    if (max_val < 0.25) {
        return false;
    }

    out_box = {static_cast<float>(srect.x + max_loc.x),
               static_cast<float>(srect.y + max_loc.y),
               static_cast<float>(srect.x + max_loc.x + entry.corr_tpl.cols),
               static_cast<float>(srect.y + max_loc.y + entry.corr_tpl.rows)};
    return true;
}

Rect2f HandTracker::associationPredict(const TrackEntry& entry, int frame_w, int frame_h) const {
    if (kalman_assoc_ && entry.kalman.inited) {
        return kalmanPredictBox(const_cast<TrackEntry&>(entry));
    }
    return predictBox(entry.track, frame_w, frame_h);
}

int HandTracker::findBestDetection(const TrackEntry& entry,
                                   const std::vector<HandDetection>& dets,
                                   const std::vector<bool>& used, int frame_w, int frame_h) const {
    const Rect2f pred = associationPredict(entry, frame_w, frame_h);
    float best_score = 0.f;
    int best_idx = -1;
    for (size_t i = 0; i < dets.size(); ++i) {
        if (used[i]) {
            continue;
        }
        const float s = matchScore(pred, dets[i].box, iou_match_thresh_, center_match_thresh_);
        if (s > best_score) {
            best_score = s;
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}

std::vector<HandTrack> HandTracker::update(const cv::Mat& frame_bgr,
                                           const std::vector<HandDetection>& high_detections,
                                           const std::vector<HandDetection>& low_detections,
                                           int frame_w,
                                           int frame_h,
                                           bool rknn_frame) {
    last_frame_w_ = frame_w;
    last_frame_h_ = frame_h;

    cv::Mat gray;
    if ((visual_mode_ == VisualMode::Corr || visual_mode_ == VisualMode::Lk) &&
        !frame_bgr.empty()) {
        cv::cvtColor(frame_bgr, gray, cv::COLOR_BGR2GRAY);
    }

    std::vector<bool> high_used(high_detections.size(), false);
    std::vector<bool> low_used(low_detections.size(), false);

    for (auto& entry : entries_) {
        entry->track.age_frames += 1;
        if (rknn_frame) {
            entry->track.rknn_missed += 1;
        }
    }

    std::vector<size_t> order(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [this](size_t a, size_t b) {
        return entries_[a]->track.age_frames > entries_[b]->track.age_frames;
    });

    auto applyDet = [&](TrackEntry& entry, const HandDetection& det, bool snap_box) {
        entry.track.last = det;
        entry.track.rknn_missed = 0;
        entry.visual_fail = 0;
        applyMeasurement(entry.track, det.box, det.score, TrackQuality::Detected, frame_w, frame_h,
                         true, snap_box);
        kalmanCorrect(entry, entry.track.smoothed_box);
        initVisualTracker(entry, frame_bgr, entry.track.smoothed_box, frame_w, frame_h);
    };

    for (size_t oi : order) {
        auto& entry = *entries_[oi];

        if (!boxOkForTrack(entry.track.last.box, frame_w, frame_h) &&
            entry.track.rknn_missed > outside_roi_miss_limit_) {
            entry.track.quality = TrackQuality::Lost;
            entry.track.active = false;
            continue;
        }
        if (entry.track.rknn_missed > rknn_lost_limit_) {
            entry.track.quality = TrackQuality::Lost;
            continue;
        }
        if (entry.track.rknn_missed > rknn_show_limit_) {
            entry.track.quality = TrackQuality::Stale;
            entry.track.active = false;
            continue;
        }

        int best_idx = findBestDetection(entry, high_detections, high_used, frame_w, frame_h);
        if (best_idx >= 0) {
            const Rect2f pred = associationPredict(entry, frame_w, frame_h);
            const Rect2f& det_box = high_detections[static_cast<size_t>(best_idx)].box;
            const float ov = rectIou(pred, det_box);
            const float cd = centerDistanceNorm(
                entry.track.has_smoothed_box ? entry.track.smoothed_box : pred, det_box);
            if ((ov < 0.08f && cd > 0.85f) || (ov < 0.12f && cd > 0.55f)) {
                best_idx = -1;
            }
        }
        if (best_idx >= 0) {
            high_used[static_cast<size_t>(best_idx)] = true;
            const Rect2f pred = associationPredict(entry, frame_w, frame_h);
            const Rect2f& det_box = high_detections[static_cast<size_t>(best_idx)].box;
            const bool snap = rectIou(pred, det_box) < rknn_snap_iou_thresh_;
            applyDet(entry, high_detections[static_cast<size_t>(best_idx)], snap);
            continue;
        }

        best_idx = findBestDetection(entry, low_detections, low_used, frame_w, frame_h);
        if (best_idx >= 0) {
            const auto& det = low_detections[static_cast<size_t>(best_idx)];
            const float old_area = entry.track.has_smoothed_box ? entry.track.smoothed_box.area()
                                                                : entry.track.last.box.area();
            const float new_area = det.box.area();
            if (old_area > 1.f && new_area > old_area * low_max_area_growth_) {
                best_idx = -1;
            }
        }
        if (best_idx >= 0) {
            low_used[static_cast<size_t>(best_idx)] = true;
            const auto& det = low_detections[static_cast<size_t>(best_idx)];
            entry.track.last = det;
            entry.track.rknn_missed = 0;
            entry.visual_fail = 0;
            const Rect2f pred = associationPredict(entry, frame_w, frame_h);
            const bool snap = rectIou(pred, det.box) < rknn_snap_iou_thresh_;
            applyMeasurement(entry.track, det.box, det.score, TrackQuality::Detected, frame_w,
                             frame_h, true, snap);
            kalmanCorrect(entry, entry.track.smoothed_box);
            initVisualTracker(entry, frame_bgr, entry.track.smoothed_box, frame_w, frame_h);
            continue;
        }

        const Rect2f cur_box =
            entry.track.has_smoothed_box ? entry.track.smoothed_box : entry.track.last.box;
        const float roi_ov =
            boxOverlapFractionInRoi(cur_box, frame_w, frame_h, detect_x_min_, detect_x_max_,
                                    detect_y_min_, detect_y_max_, roi_margin_);
        entry.track.roi_overlap = roi_ov;

        if (boxOutsideInteractionRoi(cur_box, frame_w, frame_h)) {
            entry.cv_tracker.release();
            entry.corr_tpl.release();
            entry.lk_pts.clear();
            entry.visual_fail = visual_fail_limit_;
            entry.track.missed_frames += 1;
            applyMeasurement(entry.track, cur_box, entry.track.last.score,
                             TrackQuality::Predicted, frame_w, frame_h, true);
            if (entry.track.zone == HandZone::Outside ||
                entry.track.outer_streak >= zone_exit_frames_) {
                entry.track.quality = TrackQuality::Stale;
                entry.track.active = false;
            }
            continue;
        }

        if (entry.track.rknn_missed > rknn_state_limit_) {
            entry.cv_tracker.release();
            entry.corr_tpl.release();
            entry.lk_pts.clear();
            entry.visual_fail = visual_fail_limit_;
            entry.track.missed_frames += 1;
            if (entry.track.rknn_missed > rknn_show_limit_) {
                entry.track.quality = TrackQuality::Stale;
                entry.track.active = false;
            } else {
                entry.track.quality = TrackQuality::Predicted;
            }
            continue;
        }

        const bool trust_zone = entry.track.rknn_missed <= rknn_state_limit_;

        Rect2f visual_box;
        if (entry.visual_fail < visual_fail_limit_ &&
            updateVisualTracker(entry, frame_bgr, gray, visual_box, frame_w, frame_h)) {
            const Rect2f prev = entry.track.has_smoothed_box ? entry.track.smoothed_box : cur_box;
            clampVisualBoxGrowth(prev, visual_box, low_max_area_growth_);
            if (boxOutsideInteractionRoi(visual_box, frame_w, frame_h)) {
                entry.visual_fail += 1;
                entry.track.missed_frames += 1;
                continue;
            }
            entry.visual_fail = 0;
            applyMeasurement(entry.track, visual_box, entry.track.last.score, TrackQuality::Tracked,
                             frame_w, frame_h, trust_zone);
            kalmanCorrect(entry, entry.track.smoothed_box);
            continue;
        }

        entry.visual_fail += 1;
        entry.track.missed_frames += 1;
        if (entry.track.rknn_missed > rknn_state_limit_) {
            continue;
        }
        Rect2f predicted = kalmanPredictBox(entry);
        if (!entry.kalman.inited) {
            predicted = predictBox(entry.track, frame_w, frame_h);
        } else {
            entry.kalman.cx += entry.kalman.vx;
            entry.kalman.cy += entry.kalman.vy;
        }
        clampVisualBoxGrowth(cur_box, predicted, low_max_area_growth_);
        applyMeasurement(entry.track, predicted, entry.track.last.score, TrackQuality::Predicted,
                         frame_w, frame_h, trust_zone);
    }

    const size_t entries_before_new = entries_.size();
    int skip_used = 0;
    int skip_near = 0;
    int skip_roi = 0;
    int created = 0;

    for (size_t i = 0; i < high_detections.size(); ++i) {
        if (high_used[i]) {
            ++skip_used;
            continue;
        }
        if (isNearAnyTrack(high_detections[i].box, frame_w, frame_h)) {
            ++skip_near;
            continue;
        }
        if (high_detections[i].score < spawn_min_score_) {
            ++skip_roi;
            continue;
        }
        if (!boxOkForTrack(high_detections[i].box, frame_w, frame_h)) {
            ++skip_roi;
            continue;
        }
        auto entry = std::make_unique<TrackEntry>();
        entry->track.id = next_id_++;
        entry->track.missed_frames = 0;
        entry->track.age_frames = 1;
        applyDet(*entry, high_detections[i], false);
        entries_.push_back(std::move(entry));
        ++created;
        if (track_debug_log_ && rknn_frame) {
            const auto& b = high_detections[i].box;
            std::cout << "[track-new] id=" << entries_.back()->track.id
                      << " score=" << high_detections[i].score << " box=(" << b.x1 << ","
                      << b.y1 << "," << b.x2 << "," << b.y2 << ")\n";
        }
    }

    entries_.erase(
        std::remove_if(entries_.begin(), entries_.end(),
                       [this](const std::unique_ptr<TrackEntry>& e) {
                           return e->track.rknn_missed > rknn_lost_limit_ ||
                                  e->track.quality == TrackQuality::Lost ||
                                  (!boxOkForTrack(e->track.last.box, last_frame_w_,
                                                  last_frame_h_) &&
                                   e->track.rknn_missed > outside_roi_miss_limit_) ||
                                  e->track.missed_frames > max_missed_frames_;
                       }),
        entries_.end());

    if (!gray.empty()) {
        last_gray_ = gray;
    }

    const auto visible = visibleTracks();
    if (track_debug_log_ && rknn_frame &&
        (!high_detections.empty() || !low_detections.empty())) {
        std::cout << "[tracker] in high=" << high_detections.size() << " low=" << low_detections.size()
                  << " entries_before=" << entries_before_new
                  << " new=" << created << " entries_after=" << entries_.size()
                  << " visible=" << visible.size() << " require_roi="
                  << (require_roi_for_track_ ? 1 : 0);
        if (created == 0 && !high_detections.empty()) {
            std::cout << " skip_used=" << skip_used << " skip_near=" << skip_near
                      << " skip_roi=" << skip_roi;
        }
        std::cout << std::endl;
    }

    return visible;
}

bool HandTracker::hasLiveTrack() const {
    for (const auto& entry : entries_) {
        if (entry->track.rknn_missed <= rknn_lost_limit_ &&
            entry->track.quality != TrackQuality::Lost &&
            boxOkForTrack(entry->track.last.box, last_frame_w_, last_frame_h_)) {
            return true;
        }
    }
    return false;
}

std::vector<HandTrack> HandTracker::visibleTracks() const {
    std::vector<HandTrack> visible;
    visible.reserve(entries_.size());
    for (const auto& entry : entries_) {
        const auto& t = entry->track;
        if (t.age_frames < min_display_frames_ || !t.has_smoothed_box) {
            continue;
        }
        if (t.rknn_missed > rknn_show_limit_ || t.quality == TrackQuality::Stale ||
            t.quality == TrackQuality::Lost) {
            continue;
        }
        if (t.quality == TrackQuality::Predicted && t.missed_frames > hold_frames_) {
            continue;
        }
        if (!boxOkForTrack(t.last.box, last_frame_w_, last_frame_h_)) {
            continue;
        }
        const Rect2f vis_box = t.has_smoothed_box ? t.smoothed_box : t.last.box;
        if (boxOutsideInteractionRoi(vis_box, last_frame_w_, last_frame_h_)) {
            continue;
        }
        if (!handCenterInRoi(vis_box, last_frame_w_, last_frame_h_, detect_x_min_, detect_x_max_,
                             detect_y_min_, detect_y_max_, roi_margin_)) {
            continue;
        }
        visible.push_back(t);
    }
    return visible;
}

}  // namespace fridge
