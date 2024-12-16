#include "fridge/application/gesture_app.hpp"

#include "fridge/perception/camera_source.hpp"
#include "fridge/perception/video_source.hpp"
#include "fridge/gesture/roi_geometry.hpp"
#include "fridge/vision/detect_frame_prep.hpp"

#include <algorithm>
#include <iostream>
#include <sstream>

#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

// Bump when changing logging; must appear in startup line to verify the running binary.
constexpr const char* kGestureBuildTag = "fridge-gesture-events-log-v6";

const cv::Scalar kGreen(0, 255, 0);
const cv::Scalar kCyan(255, 255, 0);
const cv::Scalar kYellow(0, 255, 255);
const cv::Scalar kGray(128, 128, 128);
const cv::Scalar kRed(0, 0, 255);
const cv::Scalar kOrange(0, 165, 255);
const cv::Scalar kBlue(255, 0, 0);
const cv::Scalar kMagenta(255, 0, 255);

cv::Scalar colorForQuality(TrackQuality q) {
    switch (q) {
        case TrackQuality::Tracked:
            return kYellow;
        case TrackQuality::Predicted:
        case TrackQuality::Stale:
            return kGray;
        case TrackQuality::Detected:
        default:
            return kGreen;
    }
}

void filterDetectRoi(std::vector<HandDetection>& dets, int w, int hgt, const AppConfig& cfg) {
    if (!cfg.detect_roi_filter) {
        return;
    }
    dets.erase(std::remove_if(dets.begin(), dets.end(),
                               [&](const HandDetection& d) {
                                   return !boxOverlapsRoi(d.box, w, hgt, cfg);
                               }),
               dets.end());
}

void drawDetBoxes(cv::Mat& img, const std::vector<HandDetection>& dets, const cv::Scalar& color,
                  int thickness, const char* tag) {
    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& b = dets[i].box;
        cv::rectangle(img, cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y1)),
                      cv::Point(static_cast<int>(b.x2), static_cast<int>(b.y2)), color, thickness);
        std::ostringstream label;
        label << tag << i << " " << dets[i].score;
        cv::putText(img, label.str(),
                    cv::Point(static_cast<int>(b.x1), std::max(14, static_cast<int>(b.y1) - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);
    }
}

void drawTrackBoxes(cv::Mat& img, const std::vector<HandTrack>& tracks, const cv::Scalar& color,
                    int thickness) {
    for (const auto& t : tracks) {
        const auto& b = t.last.box;
        cv::rectangle(img, cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y1)),
                      cv::Point(static_cast<int>(b.x2), static_cast<int>(b.y2)), color, thickness);
        std::ostringstream label;
        label << "trk" << t.id << " " << trackQualityName(t.quality);
        cv::putText(img, label.str(),
                    cv::Point(static_cast<int>(b.x1), std::max(14, static_cast<int>(b.y1) - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);
    }
}

void drawDetectPrepRegion(cv::Mat& img, const DetectFramePrep& prep) {
    if (img.empty() || prep.map_w <= 0 || prep.map_h <= 0) {
        return;
    }
    const int x2 = prep.offset_x + prep.map_w;
    const int y2 = prep.offset_y + prep.map_h;
    if (prep.offset_x == 0 && prep.offset_y == 0 && prep.map_w == img.cols &&
        prep.map_h == img.rows) {
        return;
    }
    cv::rectangle(img, cv::Point(prep.offset_x, prep.offset_y), cv::Point(x2, y2), kMagenta, 1,
                  cv::LINE_AA);
}

void logRawDetections(const std::vector<HandDetection>& dets, int frame_w, int frame_h,
                      const AppConfig& cfg, const DetectFramePrep& prep, uint64_t seq) {
    std::cout << "[raw] seq=" << seq << " count=" << dets.size() << " prep off=(" << prep.offset_x
              << "," << prep.offset_y << ") map=(" << prep.to_map_x << "," << prep.to_map_y
              << ") crop=" << (cfg.detect_roi_crop ? 1 : 0) << " roi_filter="
              << (cfg.detect_roi_filter ? 1 : 0) << " margin=" << cfg.detect_roi_margin
              << " overlap_min=" << cfg.detect_roi_overlap_min << "\n";
    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& d = dets[i];
        const float cx_n =
            frame_w > 0 ? d.box.centerX() / static_cast<float>(frame_w) : 0.f;
        const float cy_n =
            frame_h > 0 ? d.box.centerY() / static_cast<float>(frame_h) : 0.f;
        const float roi_ov =
            boxOverlapFractionInRoi(d.box, frame_w, frame_h, cfg.roi_inner_x_min,
                                    cfg.roi_inner_x_max, cfg.roi_inner_y_min, cfg.roi_inner_y_max,
                                    cfg.detect_roi_margin);
        const bool pass_roi = !cfg.detect_roi_filter || roi_ov >= cfg.detect_roi_overlap_min;
        std::cout << "[raw] #" << i << " score=" << d.score << " xy=(" << d.box.x1 << ","
                  << d.box.y1 << "," << d.box.x2 << "," << d.box.y2 << ") cx_n=" << cx_n
                  << " cy_n=" << cy_n << " roi_ov=" << roi_ov << " pass_roi=" << (pass_roi ? 1 : 0)
                  << " roi=["
                  << cfg.roi_inner_x_min << "-" << cfg.roi_inner_x_max << ","
                  << cfg.roi_inner_y_min << "-" << cfg.roi_inner_y_max << "]\n";
    }
}

void drawInteractionRoi(cv::Mat& img, const AppConfig& cfg) {
    if (img.empty()) {
        return;
    }
    const int w = img.cols;
    const int h = img.rows;
    cv::rectangle(img,
                  cv::Point(static_cast<int>(cfg.roi_inner_x_min * w),
                            static_cast<int>(cfg.roi_inner_y_min * h)),
                  cv::Point(static_cast<int>(cfg.roi_inner_x_max * w),
                            static_cast<int>(cfg.roi_inner_y_max * h)),
                  kCyan, 2);
}

cv::Mat resizeForStream(const cv::Mat& frame, int stream_width) {
    if (frame.empty() || stream_width <= 0 || frame.cols <= stream_width) {
        return frame;
    }
    const double scale = static_cast<double>(stream_width) / static_cast<double>(frame.cols);
    cv::Mat out;
    cv::resize(frame, out, cv::Size(), scale, scale, cv::INTER_AREA);
    return out;
}

bool centerInRoiBox(const Rect2f& b, int frame_w, int frame_h, const AppConfig& cfg,
                    float margin = -1.f) {
    return boxOverlapsRoi(b, frame_w, frame_h, cfg, margin);
}

const HandTrack* pickPrimaryTrack(const std::vector<HandTrack>& tracks, int frame_w, int frame_h,
                                  const AppConfig& cfg) {
    const HandTrack* best = nullptr;
    float best_roi_ov = -1.f;
    for (const auto& t : tracks) {
        const float roi_ov = boxOverlapFractionInRoi(t.last.box, frame_w, frame_h, cfg.roi_inner_x_min,
                                                     cfg.roi_inner_x_max, cfg.roi_inner_y_min,
                                                     cfg.roi_inner_y_max, cfg.detect_roi_margin);
        if (cfg.track_require_roi && roi_ov < cfg.detect_roi_overlap_min) {
            continue;
        }
        if (!best) {
            best = &t;
            best_roi_ov = roi_ov;
            continue;
        }
        if (roi_ov > best_roi_ov + 0.05f) {
            best = &t;
            best_roi_ov = roi_ov;
            continue;
        }
        if (std::abs(roi_ov - best_roi_ov) <= 0.05f) {
            if (static_cast<int>(t.quality) < static_cast<int>(best->quality)) {
                best = &t;
                best_roi_ov = roi_ov;
            } else if (t.quality == best->quality && t.last.score > best->last.score) {
                best = &t;
                best_roi_ov = roi_ov;
            }
        }
    }
    return best;
}

}  // namespace

GestureApp::GestureApp(AppConfig cfg)
    : cfg_(cfg),
      tracker_(cfg.track_max_missed_frames, cfg.track_iou_thresh, cfg.track_center_match_thresh,
               cfg.roi_inner_x_min, cfg.roi_inner_x_max, cfg.roi_inner_y_min, cfg.roi_inner_y_max,
               cfg.detect_roi_margin, cfg.detect_roi_overlap_min, cfg.track_require_roi,
               cfg.roi_inside_overlap, cfg.roi_outside_overlap, cfg.fsm_enter_inside_frames,
               cfg.fsm_exit_outside_frames, cfg.track_smooth_alpha, cfg.track_hold_frames,
               cfg.track_min_display_frames, cfg.visual_tracker, cfg.visual_fail_limit,
               cfg.rknn_state_limit, cfg.rknn_show_limit, cfg.rknn_lost_limit,
               cfg.track_low_max_area_growth, cfg.track_display_max_width_ratio,
               cfg.track_display_max_height_ratio, cfg.track_debug_log),
      recognizer_(cfg_),
      interaction_fsm_(cfg_, recognizer_),
      gate_(cfg_) {
    effective_infer_stride_ = std::max(1, cfg_.infer_stride_active);
}

std::unique_ptr<IFrameSource> GestureApp::createSource() {
    if (!cfg_.video_path.empty()) {
        return std::make_unique<VideoSource>(cfg_.video_path);
    }
    return std::make_unique<CameraSource>(cfg_);
}

bool GestureApp::init() {
    source_ = createSource();
    if (!source_ || !source_->open()) {
        return false;
    }
    if (!cfg_.infer_enabled) {
        std::cout << "[GestureApp] preview-only (no RKNN)\n";
    } else if (!async_detector_.start(cfg_)) {
        std::cerr << "[GestureApp] async RKNN init failed, model=" << cfg_.model_path << "\n";
        return false;
    } else {
        std::cout << "[GestureApp] " << kGestureBuildTag << " log="
                  << (cfg_.log_quiet && !cfg_.post_log_verbose ? "events-only" : "verbose")
                  << "\n";
    }

    if (cfg_.stream_enabled) {
        if (cfg_.stream_mode == "http_mjpeg") {
            use_http_stream_ =
                http_stream_.start(cfg_.stream_bind_host, cfg_.stream_http_port, cfg_.stream_fps,
                                   cfg_.stream_jpeg_quality);
            if (!use_http_stream_) {
                return false;
            }
        } else if (!udp_stream_.open(cfg_)) {
            std::cerr << "[GestureApp] UDP stream init failed\n";
            return false;
        }
    }
    return true;
}

void GestureApp::pushStream(const cv::Mat& frame) {
    if (!cfg_.stream_enabled || frame.empty()) {
        return;
    }
    const cv::Mat stream = resizeForStream(frame, cfg_.stream_width);
    if (use_http_stream_) {
        http_stream_.publishFrame(stream);
    } else if (udp_stream_.isOpen()) {
        udp_stream_.push(stream);
    }
}

void GestureApp::setEventCallback(EventCallback cb) { on_event_ = std::move(cb); }

bool GestureApp::shouldLogPost(int raw_high, int after_roi, int after_sanity) const {
    if (cfg_.log_quiet && !cfg_.post_log_verbose) {
        return false;
    }
    if (cfg_.post_log_verbose || !cfg_.log_quiet) {
        return true;
    }
    const bool any_hand = raw_high > 0 || after_roi > 0 || after_sanity > 0;
    const bool had_hand =
        last_post_raw_ > 0 || last_post_roi_ > 0 || last_post_sanity_ > 0;
    if (!any_hand) {
        // One line when hand pipeline goes empty; then silence until hand returns.
        return had_hand;
    }
    const int interval = std::max(0, cfg_.post_log_interval);
    if (interval > 0 && infer_frame_count_ > 0 && infer_frame_count_ % interval == 0) {
        return true;
    }
    if (last_post_raw_ < 0) {
        return true;
    }
    return raw_high != last_post_raw_ || after_roi != last_post_roi_ ||
           after_sanity != last_post_sanity_;
}

void GestureApp::emitFsmEvent(const TrackInteractionUpdate& fsm_out, int64_t timestamp_ms,
                              const HandTrack* hand) {
    const bool events_only = cfg_.log_quiet && !cfg_.post_log_verbose;

    if (fsm_out.lifecycle == InteractionLifecycle::HandEnter) {
        if (events_only) {
            std::cout << "[event] hand_enter id=" << fsm_out.active_track_id << "\n";
        }
        if (gate_.acceptLifecycle(fsm_out.lifecycle, fsm_out.active_track_id, timestamp_ms) &&
            on_event_) {
            auto e = gate_.consumePending();
            if (hand) {
                e.hand = hand->last;
            }
            on_event_(e);
        }
    }

    if (fsm_out.lifecycle == InteractionLifecycle::HandLeave) {
        if (events_only) {
            std::cout << "[event] hand_leave id=" << fsm_out.active_track_id
                      << " dwell=" << fsm_out.inside_dwell_frames << "\n";
        }
        if (gate_.acceptLifecycle(fsm_out.lifecycle, fsm_out.active_track_id, timestamp_ms) &&
            on_event_) {
            auto e = gate_.consumePending();
            if (hand) {
                e.hand = hand->last;
            }
            on_event_(e);
        }
    }

    if (fsm_out.gesture.type != GestureType::None &&
        gate_.accept(fsm_out.gesture, timestamp_ms, true)) {
        auto e = gate_.consumePending();
        if (hand) {
            e.hand = hand->last;
        }
        last_event_text_ = gestureTypeName(e.gesture);
        if (events_only) {
            std::cout << "[event] " << gestureTypeName(e.gesture) << " id=" << e.track_id
                      << "\n";
        }
        tracker_.resetGestureState(e.track_id);
        if (on_event_) {
            on_event_(e);
        }
    }
}

float GestureApp::roiMotionScore(const cv::Mat& frame) {
    updateRoiMotionMask(frame, cfg_, motion_state_);
    if (motion_state_.motion_mask.empty()) {
        return 0.f;
    }
    const int changed = cv::countNonZero(motion_state_.motion_mask);
    return static_cast<float>(changed) /
           static_cast<float>(motion_state_.motion_mask.total());
}

bool GestureApp::shouldSubmitInfer(const cv::Mat& frame) {
    last_motion_score_ = roiMotionScore(frame);
    const bool has_track = tracker_.hasLiveTrack();
    const bool motion_wake =
        cfg_.infer_motion_wake && last_motion_score_ >= cfg_.motion_wakeup_threshold;

    const int idle_stride = std::max(1, cfg_.infer_stride_idle);
    const int active_stride = std::max(1, cfg_.infer_stride_active);
    const int track_stride = std::max(1, cfg_.infer_stride_track);

    const int frame_id = submit_counter_++;
    const bool force_scan = !has_track && (frame_id % idle_stride == 0);
    const bool motion_run = motion_wake && (frame_id % active_stride == 0);
    const bool track_recheck = has_track && (frame_id % track_stride == 0);

    bool run = force_scan || motion_run || track_recheck;

    // Legacy gate: only narrows idle scan; never blocks force_scan interval entirely.
    if (cfg_.infer_motion_gated && !has_track && !motion_wake && !force_scan) {
        run = false;
    }

    if (run) {
        if (track_recheck && has_track) {
            last_rknn_submit_tag_ = "trk";
            effective_infer_stride_ = track_stride;
        } else if (motion_run) {
            last_rknn_submit_tag_ = "mot";
            effective_infer_stride_ = active_stride;
        } else {
            last_rknn_submit_tag_ = "scan";
            effective_infer_stride_ = idle_stride;
        }
    }

    static std::string last_logged_tag;
    if (run && cfg_.infer_submit_log && !cfg_.log_quiet &&
        last_rknn_submit_tag_ != last_logged_tag) {
        last_logged_tag = last_rknn_submit_tag_;
        std::cout << "[GestureApp] RKNN submit -> " << last_rknn_submit_tag_
                  << " stride=" << effective_infer_stride_ << " mot=" << last_motion_score_
                  << " trk=" << (has_track ? 1 : 0) << "\n";
    }

    return run;
}

bool GestureApp::runOnce(cv::Mat& vis_frame) {
    cv::Mat frame;
    FrameMeta meta;
    if (!source_->grab(frame, meta)) {
        return false;
    }

    vis_frame = frame;
    drawInteractionRoi(vis_frame, cfg_);

    if (!cfg_.infer_enabled) {
        pushStream(vis_frame);
        return true;
    }

    if (shouldSubmitInfer(frame)) {
        DetectFramePrep prep = buildDetectFramePrep(frame, cfg_);
        if (!prep.bgr.empty()) {
            async_detector_.submitDetectFrame(prep.bgr.clone(), prep);
        }
    }

    bool new_rknn = false;
    HandDetectResult det;
    DetectFramePrep det_prep;
    uint64_t seq = 0;
    if (async_detector_.consumeIfNew(det, det_prep, seq)) {
        new_rknn = true;
        ++infer_frame_count_;
        last_consumed_seq_ = seq;
        const int raw_high = static_cast<int>(det.high.size());
        const int raw_low = static_cast<int>(det.low.size());

        mapDetectionsToFullFrame(det.high, det_prep, frame.cols, frame.rows);
        mapDetectionsToFullFrame(det.low, det_prep, frame.cols, frame.rows);

        last_mapped_high_ = det.high;

        last_raw_decode_ = det.high;

        if (cfg_.draw_raw_decode_only) {
            std::cout << "[raw-only] raw=" << det.high.size() << " (bypassing roi/sanity/tracker)"
                      << " max=" << det.max_score << " ch_major_max=" << det.ch_major_max
                      << " box_major_max=" << det.box_major_max << "\n";
            for (size_t i = 0; i < det.high.size(); ++i) {
                const auto& b = det.high[i].box;
                std::cout << "  raw#" << i << " score=" << det.high[i].score << " xyxy=(" << b.x1
                          << "," << b.y1 << "," << b.x2 << "," << b.y2 << ")\n";
            }
        }

        if (cfg_.debug_draw_pipeline) {
            debug_raw_high_ = det.high;
            debug_prep_ = det_prep;
            debug_prep_seq_ = seq;
            logRawDetections(debug_raw_high_, meta.width, meta.height, cfg_, det_prep, seq);
        }

        if (cfg_.detect_center_y_min > 0.f) {
            filterDetectionsByCenterY(det.high, frame.rows, cfg_.detect_center_y_min);
            filterDetectionsByCenterY(det.low, frame.rows, cfg_.detect_center_y_min);
        }

        filterDetectRoi(det.high, frame.cols, frame.rows, cfg_);
        filterDetectRoi(det.low, frame.cols, frame.rows, cfg_);
        const int after_roi_high = static_cast<int>(det.high.size());
        const int after_roi_low = static_cast<int>(det.low.size());
        if (cfg_.debug_draw_pipeline) {
            debug_roi_high_ = det.high;
        }

        // Async 检测结果与当前帧 motion mask 可能错位，先禁用 motion overlap 参与删框。
        AppConfig cfg_no_motion = cfg_;
        cfg_no_motion.box_motion_overlap_min = 0.f;
        filterHandDetections(det.high, meta.width, meta.height, cfg_no_motion, nullptr);
        filterHandDetections(det.low, meta.width, meta.height, cfg_no_motion, nullptr);
        const int after_sanity_high = static_cast<int>(det.high.size());
        const int after_sanity_low = static_cast<int>(det.low.size());
        if (cfg_.debug_draw_pipeline) {
            debug_sanity_high_ = det.high;
        }

        if (!cfg_.log_quiet || cfg_.post_log_verbose) {
            const bool log_post = shouldLogPost(raw_high, after_roi_high, after_sanity_high);
            const bool sanity_drop = raw_high > 0 && after_sanity_high == 0;
            if (log_post || sanity_drop) {
                if (cfg_.post_log_verbose && !det.high.empty()) {
                    std::cout << "[post] map det=" << det_prep.detect_w << "x" << det_prep.detect_h
                              << " src=" << det_prep.map_w << "x" << det_prep.map_h << " full="
                              << frame.cols << "x" << frame.rows << " scale=(" << det_prep.to_map_x
                              << "," << det_prep.to_map_y << ") off=(" << det_prep.offset_x << ","
                              << det_prep.offset_y << ")\n";
                    for (size_t i = 0; i < det.high.size(); ++i) {
                        const auto& b = det.high[i].box;
                        const float roi_ov = boxOverlapFractionInRoi(
                            b, frame.cols, frame.rows, cfg_.roi_inner_x_min, cfg_.roi_inner_x_max,
                            cfg_.roi_inner_y_min, cfg_.roi_inner_y_max, cfg_.detect_roi_margin);
                        std::cout << "[post] det" << i << " score=" << det.high[i].score
                                  << " xyxy=(" << b.x1 << "," << b.y1 << "," << b.x2 << ","
                                  << b.y2 << ") roi_ov=" << roi_ov << "\n";
                    }
                }
                std::cout << "[post] seq=" << seq << " raw=" << raw_high << " roi=" << after_roi_high
                          << " sanity=" << after_sanity_high << " max=" << det.max_score << "\n";
            }
        }

        last_post_raw_ = raw_high;
        last_post_roi_ = after_roi_high;
        last_post_sanity_ = after_sanity_high;

        last_det_high_ = det.high;
        cached_tracks_ = tracker_.update(frame, det.high, det.low, meta.width, meta.height, true);

        static int zero_det_streak = 0;
        if (!cfg_.log_quiet || cfg_.post_log_verbose) {
            if (det.high.empty()) {
                ++zero_det_streak;
                if (zero_det_streak == 1 || zero_det_streak == cfg_.rknn_show_limit) {
                    std::cout << "[detect] RKNN empty x" << zero_det_streak << " async#"
                              << async_detector_.inferCount() << "\n";
                }
            } else {
                if (zero_det_streak > 0) {
                    std::cout << "[detect] RKNN hand back after " << zero_det_streak
                              << " empty inferences\n";
                }
                zero_det_streak = 0;
            }
        }
    } else {
        cached_tracks_ = tracker_.update(frame, {}, {}, meta.width, meta.height, false);
    }

    if (cfg_.draw_raw_decode_only) {
        drawInteractionRoi(vis_frame, cfg_);
        drawDetBoxes(vis_frame, last_raw_decode_, kRed, 2, "raw");
        cv::putText(vis_frame, "RAW DECODE ONLY (no roi/sanity/tracker)",
                    cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.6, kYellow, 2);
        pushStream(vis_frame);
        return true;
    }

    std::vector<HandTrack> draw_list = cached_tracks_;
    if (cfg_.track_require_roi) {
        draw_list.erase(std::remove_if(draw_list.begin(), draw_list.end(),
                                       [&](const HandTrack& t) {
                                           return !centerInRoiBox(t.last.box, meta.width,
                                                                  meta.height, cfg_);
                                       }),
                        draw_list.end());
    }
    draw_list.erase(
        std::remove_if(draw_list.begin(), draw_list.end(),
                       [&](const HandTrack& t) {
                           const Rect2f b =
                               t.has_smoothed_box ? t.smoothed_box : t.last.box;
                           if (!handCenterInRoi(b, meta.width, meta.height, cfg_.roi_inner_x_min,
                                                cfg_.roi_inner_x_max, cfg_.roi_inner_y_min,
                                                cfg_.roi_inner_y_max, cfg_.detect_roi_margin)) {
                               return true;
                           }
                           return boxOverlapFractionInRoi(
                                      b, meta.width, meta.height, cfg_.roi_inner_x_min,
                                      cfg_.roi_inner_x_max, cfg_.roi_inner_y_min,
                                      cfg_.roi_inner_y_max, cfg_.detect_roi_margin) <=
                                  cfg_.roi_outside_overlap;
                       }),
        draw_list.end());
    if (cfg_.max_display_hands > 0 &&
        static_cast<int>(draw_list.size()) > cfg_.max_display_hands) {
        const HandTrack* primary = pickPrimaryTrack(draw_list, meta.width, meta.height, cfg_);
        draw_list.clear();
        if (primary) {
            draw_list.push_back(*primary);
        }
    }

    const HandTrack* primary = pickPrimaryTrack(draw_list, meta.width, meta.height, cfg_);

    if (!new_rknn && primary && primary->rknn_missed > cfg_.rknn_show_limit) {
        draw_list.clear();
        primary = nullptr;
    }

    if (cfg_.debug_draw_pipeline) {
        drawDetectPrepRegion(vis_frame, debug_prep_);
        drawDetBoxes(vis_frame, debug_raw_high_, kRed, 2, "R");
        drawDetBoxes(vis_frame, debug_roi_high_, kOrange, 2, "O");
        drawDetBoxes(vis_frame, debug_sanity_high_, kGreen, 2, "G");
        drawTrackBoxes(vis_frame, cached_tracks_, kBlue, 2);
        cv::putText(vis_frame, "R=raw O=roi G=sanity B=track M=crop",
                    cv::Point(12, vis_frame.rows - 44), cv::FONT_HERSHEY_SIMPLEX, 0.55, kYellow, 2);
        std::ostringstream prep_hud;
        prep_hud << "prep seq=" << debug_prep_seq_ << " off=" << debug_prep_.offset_x << ","
                 << debug_prep_.offset_y << " map=" << debug_prep_.to_map_x << "x"
                 << debug_prep_.to_map_y;
        cv::putText(vis_frame, prep_hud.str(), cv::Point(12, vis_frame.rows - 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, kMagenta, 1);
    }

    if (cfg_.draw_detection_boxes && new_rknn && !last_mapped_high_.empty()) {
        drawDetBoxes(vis_frame, last_mapped_high_, kRed, 2, "det");
    }

    if (!cfg_.debug_draw_pipeline) {
        for (const auto& t : draw_list) {
            const auto& b = t.last.box;
            const int thickness = (primary && primary->id == t.id) ? 3 : 2;
            const cv::Scalar color = colorForQuality(t.quality);
            cv::rectangle(vis_frame, cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y1)),
                          cv::Point(static_cast<int>(b.x2), static_cast<int>(b.y2)), color,
                          thickness);

            std::ostringstream label;
            label.precision(2);
            label << std::fixed << "hand " << t.last.score << " " << trackQualityName(t.quality)
                  << " " << handZoneName(t.zone);
            cv::putText(vis_frame, label.str(),
                        cv::Point(static_cast<int>(b.x1), std::max(20, static_cast<int>(b.y1) - 6)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.65, color, 2);
        }
    }

    const auto fsm_out =
        interaction_fsm_.update(cached_tracks_, frame.cols, frame.rows);
    last_fsm_state_ = fsm_out.state;

    const HandTrack* fsm_hand = nullptr;
    for (const auto& t : cached_tracks_) {
        if (t.id == fsm_out.active_track_id) {
            fsm_hand = &t;
            break;
        }
    }
    if (!fsm_hand) {
        fsm_hand = pickStableTrack(cached_tracks_, frame.cols, frame.rows, cfg_);
    }

    if (fsm_out.lifecycle == InteractionLifecycle::HandEnter) {
        last_event_text_ = "hand_enter";
    } else if (fsm_out.lifecycle == InteractionLifecycle::HandLeave) {
        last_event_text_ = "hand_leave";
        if (fsm_out.gesture.type != GestureType::None) {
            const auto& b = fsm_hand ? fsm_hand->last.box : Rect2f{};
            if (fsm_hand) {
                cv::putText(vis_frame, gestureTypeName(fsm_out.gesture.type),
                            cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y2) + 20),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, kGreen, 2);
            }
        }
    }
    emitFsmEvent(fsm_out, meta.timestamp_ms, fsm_hand);

    if (primary) {
        if (primary->zone != last_hud_zone_) {
            if (cfg_.log_quiet && !cfg_.post_log_verbose) {
                if (primary->zone == HandZone::Inside) {
                    std::cout << "[zone] enter id=" << primary->id << "\n";
                } else if (last_hud_zone_ == HandZone::Inside) {
                    std::cout << "[zone] leave id=" << primary->id << "\n";
                }
            } else if (primary->id != last_hud_track_id_ || primary->zone != last_hud_zone_) {
                std::cout << "[zone] id=" << primary->id << " "
                          << handZoneName(last_hud_zone_) << " -> "
                          << handZoneName(primary->zone) << "\n";
            }
            last_hud_zone_ = primary->zone;
            last_hud_track_id_ = primary->id;
        }
        std::ostringstream hud;
        hud << "id=" << primary->id << " q=" << trackQualityName(primary->quality)
            << " zone=" << handZoneName(primary->zone) << " ov=" << primary->roi_overlap
            << " fsm=" << interactionFsmStateName(fsm_out.state)
            << " dwell=" << fsm_out.inside_dwell_frames
            << " miss=" << primary->missed_frames << " rknn_miss=" << primary->rknn_missed
            << " trk=" << cached_tracks_.size() << " det=" << last_det_high_.size()
            << " rknn=" << last_rknn_submit_tag_ << " mot=" << last_motion_score_
            << " async#" << async_detector_.inferCount();
        cv::putText(vis_frame, hud.str(), cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65, kYellow,
                    2);
    } else {
        std::ostringstream hud;
        hud << "fsm=" << interactionFsmStateName(fsm_out.state)
            << " trk=" << cached_tracks_.size() << " det=" << last_det_high_.size()
            << " rknn=" << last_rknn_submit_tag_ << " mot=" << last_motion_score_
            << " scan/" << cfg_.infer_stride_idle << " async#" << async_detector_.inferCount();
        cv::putText(vis_frame, hud.str(), cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65, kYellow,
                    2);
    }

    if (!last_event_text_.empty()) {
        cv::putText(vis_frame, last_event_text_, cv::Point(12, vis_frame.rows - 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, kGreen, 2);
    }

    pushStream(vis_frame);
    return true;
}

void GestureApp::shutdown() {
    async_detector_.stop();
    http_stream_.stop();
    udp_stream_.close();
    if (source_) {
        source_->close();
    }
}

}  // namespace fridge
