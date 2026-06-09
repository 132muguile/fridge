#include "fridge/application/gesture_app.hpp"

#include "fridge/inventory/inventory_review.hpp"
#include "fridge/inventory/manual_review.hpp"
#include "fridge/event/event_log.hpp"
#include "fridge/perception/door_sensor.hpp"
#include "fridge/session/session_types.hpp"
#include "fridge/perception/camera_source.hpp"
#include "fridge/perception/video_source.hpp"
#include "fridge/gesture/roi_geometry.hpp"
#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/runtime/npu_executor.hpp"
#include "fridge/runtime/postprocess_executor.hpp"
#include "fridge/runtime/preprocess_executor.hpp"
#include "fridge/core/detect_quality.hpp"
#include "fridge/vision/item_tile_infer.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

// Bump when changing logging; must appear in startup line to verify the running binary.
constexpr const char* kGestureBuildTag = "fridge-gesture-inventory-closure-v1";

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
        const auto& b = t.has_smoothed_box ? t.smoothed_box : t.last.box;
        cv::rectangle(img, cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y1)),
                      cv::Point(static_cast<int>(b.x2), static_cast<int>(b.y2)), color, thickness);
        std::ostringstream label;
        label << "trk" << t.id << " " << trackQualityName(t.quality);
        cv::putText(img, label.str(),
                    cv::Point(static_cast<int>(b.x1), std::max(14, static_cast<int>(b.y1) - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);
    }
}

void drawItemBoxes(cv::Mat& img, const std::vector<ItemDetection>& items, float scale = 1.f) {
    const cv::Scalar color(0, 140, 255);
    for (const auto& it : items) {
        const auto& b = it.box;
        const int x1 = static_cast<int>(b.x1 * scale);
        const int y1 = static_cast<int>(b.y1 * scale);
        const int x2 = static_cast<int>(b.x2 * scale);
        const int y2 = static_cast<int>(b.y2 * scale);
        cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
        std::ostringstream label;
        label.precision(2);
        label << std::fixed << it.class_name << " " << it.score;
        cv::putText(img, label.str(), cv::Point(x1, std::max(18, y1 - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
    }
}

std::vector<ItemDetection> visibleItemsForDraw(const std::vector<ItemDetection>& items,
                                               const AppConfig& cfg) {
    const float thr =
        cfg.item_draw_min_score > 0.f ? cfg.item_draw_min_score : cfg.item_conf_threshold;
    std::vector<ItemDetection> visible;
    visible.reserve(items.size());
    for (const auto& it : items) {
        if (it.score >= thr) {
            visible.push_back(it);
        }
    }
    return visible;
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
            detectRoiOverlap(d.box, frame_w, frame_h, cfg);
        const bool pass_roi = !cfg.detect_roi_filter || roi_ov >= cfg.detect_roi_overlap_min;
        std::cout << "[raw] #" << i << " score=" << d.score << " xy=(" << d.box.x1 << ","
                  << d.box.y1 << "," << d.box.x2 << "," << d.box.y2 << ") cx_n=" << cx_n
                  << " cy_n=" << cy_n << " roi_ov=" << roi_ov << " pass_roi=" << (pass_roi ? 1 : 0)
                  << " roi=["
                  << cfg.detect_roi_x_min << "-" << cfg.detect_roi_x_max << ","
                  << cfg.detect_roi_y_min << "-" << cfg.detect_roi_y_max << "]\n";
    }
}

void drawNormRoi(cv::Mat& img, float x0, float x1, float y0, float y1, const cv::Scalar& color,
                 int thick) {
    const int w = img.cols;
    const int h = img.rows;
    cv::rectangle(img, cv::Point(static_cast<int>(x0 * w), static_cast<int>(y0 * h)),
                  cv::Point(static_cast<int>(x1 * w), static_cast<int>(y1 * h)), color, thick);
}

void drawInteractionRoi(cv::Mat& img, const AppConfig& cfg) {
    if (img.empty()) {
        return;
    }
    drawNormRoi(img, cfg.detect_roi_x_min, cfg.detect_roi_x_max, cfg.detect_roi_y_min,
                cfg.detect_roi_y_max, kCyan, 2);
    drawNormRoi(img, cfg.entry_boundary_x_min, cfg.entry_boundary_x_max, cfg.entry_boundary_y_min,
                cfg.entry_boundary_y_max, kOrange, 2);
    drawNormRoi(img, cfg.inside_roi_x_min, cfg.inside_roi_x_max, cfg.inside_roi_y_min,
                cfg.inside_roi_y_max, kGreen, 2);
    drawNormRoi(img, cfg.item_roi_x_min, cfg.item_roi_x_max, cfg.item_roi_y_min, cfg.item_roi_y_max,
                kBlue, 2);
    drawNormRoi(img, cfg.inventory_roi_x_min, cfg.inventory_roi_x_max, cfg.inventory_roi_y_min,
                cfg.inventory_roi_y_max, kMagenta, 2);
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

double fitFontForText(const std::string& text, int max_px_width, double start_font, int thick) {
    double font = start_font;
    while (font >= 0.38) {
        int baseline = 0;
        const cv::Size sz =
            cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font, thick, &baseline);
        if (sz.width <= max_px_width) {
            return font;
        }
        font -= 0.06;
    }
    return 0.38;
}

void drawReadableStreamHud(cv::Mat& img, const std::string& line1, const std::string& line2,
                           const std::string& event) {
    if (img.empty()) {
        return;
    }
    const float scale =
        std::clamp(static_cast<float>(img.cols) / 1280.f, 0.5f, 1.15f);
    const int thick = 2;
    const int bar_h = static_cast<int>(24.f * scale) + 10;
    const int max_text_w = std::max(80, img.cols - 20);

    int y = 0;
    auto draw_bar = [&](const std::string& text, const cv::Scalar& color) {
        if (text.empty()) {
            return;
        }
        const double base_font = 0.45 + 0.35 * static_cast<double>(scale);
        const double font = fitFontForText(text, max_text_w, base_font, thick);
        cv::rectangle(img, cv::Point(0, y), cv::Point(img.cols, y + bar_h), cv::Scalar(0, 0, 0),
                      cv::FILLED);
        cv::putText(img, text, cv::Point(10, y + bar_h - 8), cv::FONT_HERSHEY_SIMPLEX, font, color,
                    thick, cv::LINE_AA);
        y += bar_h;
    };

    draw_bar(line1, kYellow);
    draw_bar(line2, kYellow);
    if (!event.empty()) {
        const int bottom = std::max(0, img.rows - bar_h);
        const double base_font = 0.5 + 0.35 * static_cast<double>(scale);
        const double font = fitFontForText(event, max_text_w, base_font, thick);
        cv::rectangle(img, cv::Point(0, bottom), cv::Point(img.cols, bottom + bar_h),
                      cv::Scalar(0, 0, 0), cv::FILLED);
        cv::putText(img, event, cv::Point(10, bottom + bar_h - 8), cv::FONT_HERSHEY_SIMPLEX, font,
                    kGreen, thick, cv::LINE_AA);
    }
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
        const float roi_ov = detectRoiOverlap(t.last.box, frame_w, frame_h, cfg);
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
               cfg.detect_roi_x_min, cfg.detect_roi_x_max, cfg.detect_roi_y_min, cfg.detect_roi_y_max,
               cfg.entry_boundary_x_min, cfg.entry_boundary_x_max, cfg.entry_boundary_y_min,
               cfg.entry_boundary_y_max, cfg.inside_roi_x_min, cfg.inside_roi_x_max,
               cfg.inside_roi_y_min, cfg.inside_roi_y_max, cfg.detect_roi_margin,
               cfg.detect_roi_overlap_min, cfg.track_require_roi,
               cfg.roi_inside_overlap, cfg.roi_outside_overlap, cfg.fsm_enter_inside_frames,
               cfg.fsm_exit_outside_frames, cfg.track_smooth_alpha, cfg.track_hold_frames,
               cfg.track_min_display_frames, cfg.visual_tracker, cfg.visual_fail_limit,
               cfg.rknn_state_limit, cfg.rknn_show_limit, cfg.rknn_lost_limit,
               cfg.track_low_max_area_growth, cfg.track_display_max_width_ratio,
               cfg.track_display_max_height_ratio, cfg.track_debug_log,
               cfg.track_spawn_min_score, cfg.track_rknn_snap_iou, cfg.track_kalman_assoc),
      recognizer_(cfg_),
      interaction_fsm_(cfg_, recognizer_),
      gate_(cfg_),
      door_sensor_(cfg_),
      session_(cfg_),
      inventory_(cfg_),
      review_queue_(cfg_.review_queue_path),
      session_replay_(cfg_.session_replay_dir),
      interaction_(cfg_, inventory_),
      session_fusion_(cfg_),
      item_scan_scheduler_(cfg_) {
    if (!cfg_.detect_quality_preset.empty()) {
        applyDetectQualityPreset(cfg_, cfg_.detect_quality_preset);
    }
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

    if (cfg_.item_detector_enabled) {
        if (!async_item_detector_.start(cfg_)) {
            std::cerr << "[GestureApp] async item detector init failed — item RKNN unavailable\n";
        }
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

    if (cfg_.door_sensor_enabled && !door_sensor_.init()) {
        std::cerr << "[GestureApp] door sensor disabled (GPIO unavailable)\n";
        if (cfg_.door_sensor_required) {
            return false;
        }
    }
    if (!cfg_.inventory_json_path.empty()) {
        inventory_.load(cfg_.inventory_json_path);
    }
    review_queue_.setPath(cfg_.review_queue_path);
    session_replay_.setBaseDir(cfg_.session_replay_dir);
    interaction_.setInteractionCallback([this](const InteractionRecord& r) {
        InteractionRecord copy = r;
        onInteractionRecord(std::move(copy));
    });
    std::cout << "[GestureApp] inventory_file=" << cfg_.inventory_json_path
              << " review_queue=" << cfg_.review_queue_path
              << " session_replay=" << cfg_.session_replay_dir << "\n";
    std::cout << "[GestureApp] session_event_fusion=on (before@open after@close)\n";
    std::cout << "[GestureApp] item_timed_scan="
              << (cfg_.item_timed_scan_enabled ? "on" : "off")
              << " close=" << cfg_.item_closed_scan_duration_ms
              << "ms open=" << cfg_.item_open_scan_duration_ms << "ms"
              << " continuous=" << (cfg_.item_continuous_scan_enabled ? "on" : "off")
              << "\n";
    std::cout << "[GestureApp] inventory: reconcile_closed="
              << (cfg_.inventory_reconcile_on_closed_scan ? "on" : "off")
              << " door_diff=" << (cfg_.inventory_door_diff_update ? "on" : "off")
              << " hand_item_infer="
              << (cfg_.item_infer_during_hand_session ? "on" : "off")
              << " hand_held="
              << (cfg_.hand_held_infer_enabled ? "on" : "off") << "\n";
    std::cout << "[GestureApp] session bootstrap="
              << (cfg_.session_bootstrap_enabled ? "on" : "off") << " phase=boot_idle\n";
    std::cout << "[GestureApp] item_closed_monitor=on (door closed -> continuous item infer)\n";
    std::cout << "[GestureApp] detect_quality=" << cfg_.detect_quality_preset
              << " hand_max_w=" << cfg_.detect_max_width
              << " item_max_w=" << cfg_.item_detect_max_width << "\n";
    return true;
}

void GestureApp::applyQualityPreset(const std::string& preset_id) {
    if (!applyDetectQualityPreset(cfg_, preset_id)) {
        std::cerr << "[GestureApp] unknown detect quality preset: " << preset_id << "\n";
        return;
    }
    async_detector_.clearPending();
    async_item_detector_.clearPending();
    tracker_.clearAll();
    cached_tracks_.clear();
    last_det_high_.clear();
    last_mapped_high_.clear();
    last_det_prep_ = {};
    item_stabilizer_.reset();
    last_item_detections_.clear();
    submit_counter_ = 0;
    item_infer_counter_ = 0;
    hand_zero_det_streak_ = 0;
    const DetectQualityPresetDef* p = findDetectQualityPreset(preset_id);
    std::cout << "[GestureApp] detect_quality -> " << preset_id;
    if (p) {
        std::cout << " (" << p->label << " hand=" << p->detect_max_width
                  << " item=" << p->item_detect_max_width << ")";
    }
    std::cout << "\n";
}

void GestureApp::pollHttpCommands() {
    if (!use_http_stream_) {
        return;
    }
    if (auto preset = http_stream_.consumePendingQualityPreset()) {
        applyQualityPreset(*preset);
    }
    if (auto review = http_stream_.consumePendingReviewAction()) {
        applyReviewAction(review->entry_id, review->action);
    }
}

bool GestureApp::applyReviewAction(int entry_id, const std::string& action) {
    if (entry_id < 0 || action.empty()) {
        return false;
    }
    auto entry = review_queue_.entryAt(entry_id);
    if (!entry) {
        std::cerr << "[review] missing queue entry id=" << entry_id << "\n";
        return false;
    }

    if (action == "reject") {
        review_queue_.removeAt(entry_id);
        inventory_.dropPendingReview(entry->session_id, entry->timestamp_ms);
        const std::string line = manualReviewJsonl("manual_rejected", *entry, nullptr);
        std::cout << "[review] rejected id=" << entry_id << " session=" << entry->session_id
                  << "\n";
        if (!cfg_.event_jsonl_path.empty()) {
            appendJsonlLine(cfg_.event_jsonl_path, line);
        }
        if (use_http_stream_) {
            http_stream_.pushEventJson(line);
        }
        return true;
    }

    ConfirmedInfo confirmed;
    if (!resolveManualConfirmed(*entry, action, confirmed)) {
        std::cerr << "[review] cannot resolve action=" << action << " id=" << entry_id << "\n";
        return false;
    }

    std::vector<ItemCountDelta> delta;
    if (!inventory_.tryApplyConfirmed(confirmed, entry->timestamp_ms, entry->session_id, delta)) {
        std::cerr << "[review] inventory rejected " << fridgeEventTypeName(confirmed.type) << ":"
                  << confirmed.class_name << "\n";
        return false;
    }

    review_queue_.removeAt(entry_id);
    inventory_.dropPendingReview(entry->session_id, entry->timestamp_ms);

    const char* log_action =
        (action == "confirm") ? "manual_confirmed" : "manual_corrected";
    const std::string line = manualReviewJsonl(log_action, *entry, &confirmed);
    last_event_text_ = std::string(log_action) + ":" + confirmed.class_name;
    std::cout << "[review] " << log_action << " id=" << entry_id << " "
              << fridgeEventTypeName(confirmed.type) << ":" << confirmed.class_name << " qty="
              << confirmed.quantity << "\n";
    if (!cfg_.event_jsonl_path.empty()) {
        appendJsonlLine(cfg_.event_jsonl_path, line);
    }
    if (use_http_stream_) {
        http_stream_.pushEventJson(line);
    }
    return true;
}

void GestureApp::pushStream(const cv::Mat& frame) {
    if (!cfg_.stream_enabled || frame.empty()) {
        return;
    }
    cv::Mat stream = resizeForStream(frame, cfg_.stream_width);
    const float scale =
        frame.cols > 0 ? static_cast<float>(stream.cols) / static_cast<float>(frame.cols) : 1.f;
    if (cfg_.draw_item_boxes) {
        const auto visible = visibleItemsForDraw(last_item_detections_, cfg_);
        if (!visible.empty()) {
            drawItemBoxes(stream, visible, scale);
        }
    }
    if (cfg_.stream_readable_hud && !stream.empty()) {
        if (doorClosedForItemScan()) {
            if (door_sensor_.active()) {
                stream_status_line1_ =
                    std::string("door=") + doorStateName(door_sensor_.state());
            }
            stream_status_line2_ = std::string("item_scan n=") +
                                   std::to_string(last_item_detections_.size()) +
                                   " | closed_monitor | " + kGestureBuildTag;
        }
        std::string hud_event = last_event_text_;
        if (itemInferActiveNow(last_session_gate_, last_frame_ts_ms_)) {
            hud_event = "item_scan: " + std::to_string(last_item_detections_.size()) + " objects";
        }
        drawReadableStreamHud(stream, stream_status_line1_, stream_status_line2_, hud_event);
    }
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

std::string fridgeEventJsonLine(const FridgeEvent& e) { return fridgeEventToJsonl(e); }

void GestureApp::pushHttpEvent(const FridgeEvent& e) {
    if (!use_http_stream_) {
        return;
    }
    http_stream_.pushEventJson(fridgeEventJsonLine(e));
}

void GestureApp::emitFridgeEvent(FridgeEventType type, int64_t timestamp_ms,
                                 const std::string& reason, int session_id) {
    FridgeEvent e;
    e.type = type;
    e.timestamp_ms = timestamp_ms;
    e.confidence = 1.f;
    e.session_id = session_id >= 0 ? session_id : session_.sessionId();
    e.reason = reason;
    last_event_text_ = fridgeEventTypeName(type);
    if (!reason.empty() && (type == FridgeEventType::SessionStart ||
                            type == FridgeEventType::SessionEnd)) {
        last_event_text_ += ":" + reason;
    }
    const bool events_only = cfg_.log_quiet && !cfg_.post_log_verbose;
    if (events_only) {
        std::cout << "[event] " << fridgeEventTypeName(type);
        if (!reason.empty()) {
            std::cout << " reason=" << reason;
        }
        std::cout << " session=" << e.session_id << "\n";
    }
    if (type == FridgeEventType::DoorClosed) {
        resetInteractionOnDoorClose();
        async_detector_.clearPending();
        async_item_detector_.clearPending();
        item_stabilizer_.reset();
        item_scan_ready_ms_ = 0;
        item_infer_counter_ = 0;
        item_last_log_ms_ = 0;
        item_scan_scheduler_.onDoorClosed(timestamp_ms);
    }
    if (type == FridgeEventType::DoorOpen) {
        last_item_detections_.clear();
        item_stabilizer_.reset();
        item_scan_ready_ms_ = 0;
        item_infer_counter_ = 0;
        item_last_log_ms_ = 0;
        item_scan_scheduler_.onDoorOpen(timestamp_ms);
    }
    if (type == FridgeEventType::SessionStart) {
        std::vector<ItemDetection> seed_before;
        if (cfg_.item_timed_scan_enabled) {
            seed_before = filterItemsInInventoryRoi(item_scan_scheduler_.closedBaseline(),
                                                    cfg_.capture_width, cfg_.capture_height, cfg_);
        }
        session_fusion_.onSessionStart(e.session_id, seed_before);
        interaction_.onSessionStart(e.session_id, timestamp_ms);
    }
    if (type == FridgeEventType::SessionEnd) {
        interaction_.onSessionEnd(e.session_id, timestamp_ms);
    }
    pushHttpEvent(e);
    if (on_event_) {
        on_event_(e);
    }
}

void GestureApp::pollDoorAndSession(int64_t timestamp_ms) {
    DoorState door = DoorState::Unknown;
    if (door_sensor_.active()) {
        door = door_sensor_.state();
        if (auto edge = door_sensor_.poll(timestamp_ms)) {
            const FridgeEventType door_ev =
                *edge == DoorState::Open ? FridgeEventType::DoorOpen : FridgeEventType::DoorClosed;
            emitFridgeEvent(door_ev, timestamp_ms, doorStateName(*edge));
            session_.onDoorChange(*edge, timestamp_ms);
        }
    }
    session_.tick(timestamp_ms, door);
    while (auto se = session_.consumePendingEvent()) {
        const FridgeEventType type = se->type == SessionEventType::SessionStart
                                         ? FridgeEventType::SessionStart
                                         : FridgeEventType::SessionEnd;
        emitFridgeEvent(type, se->timestamp_ms, se->reason, se->session_id);
    }
}

namespace {

Rect2f handBoxFromTrack(const HandTrack* hand) {
    if (!hand) {
        return {};
    }
    return hand->has_smoothed_box ? hand->smoothed_box : hand->last.box;
}

void submitItemSnapshot(AsyncItemDetector& detector, const cv::Mat& frame, const char* tag,
                        int session_id) {
    if (frame.empty() || !tag || !tag[0]) {
        return;
    }
    detector.submitSnapshot(frame.clone(), tag, session_id);
}

}  // namespace

void GestureApp::runInteractionPipeline(const cv::Mat& frame, const FrameMeta& meta) {
    if (!cfg_.item_detector_enabled || !async_item_detector_.isReady() || frame.empty()) {
        return;
    }

    interaction_.tick(meta.timestamp_ms);

    std::string tag;
    int sid = 0;
    std::vector<ItemDetection> items;
    uint64_t snap_seq = 0;
    if (async_item_detector_.consumeSnapshotIfNew(tag, sid, items, snap_seq)) {
        const auto stabilized = item_stabilizer_.update(items, cfg_);
        interaction_.onSnapshotReady(tag.c_str(), sid, meta.timestamp_ms, stabilized);
        last_item_detections_ = interaction_.displayItems();
    }

    if (interaction_.needsSnapshot()) {
        const bool legacy_snapshots = !cfg_.item_timed_scan_enabled;
        const bool hand_snapshots =
            cfg_.item_timed_scan_enabled && cfg_.item_infer_during_hand_session &&
            session_.handItemInferActive(meta.timestamp_ms);
        if (legacy_snapshots || hand_snapshots) {
            if (auto snap_tag = interaction_.pendingSnapshotTag()) {
                async_item_detector_.submitSnapshot(frame.clone(), std::string(*snap_tag),
                                                    interaction_.pendingSnapshotSessionId());
                interaction_.markSnapshotSubmitted();
            }
        }
    }
}

void GestureApp::submitItemDetectFrame(const cv::Mat& frame) {
    if (cfg_.item_tile_enabled) {
        DetectFramePrep prep = makeFullFrameDetectPrep(frame.cols, frame.rows);
        async_item_detector_.submitDetectFrame(frame.clone(), prep);
        return;
    }
    DetectFramePrep prep = buildItemDetectFramePrep(frame, cfg_);
    // #region agent log
    {
        std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
        _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"C\",\"location\":\"gesture_app.cpp:submitItemDetectFrame\","
            << "\"message\":\"item infer submit\",\"data\":{\"frame_w\":" << frame.cols
            << ",\"frame_h\":" << frame.rows << ",\"prep_empty\":" << (prep.bgr.empty() ? 1 : 0)
            << ",\"detect_w\":" << prep.detect_w << ",\"detect_h\":" << prep.detect_h
            << "},\"timestamp\":"
            << std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
                   .count()
            << "}\n";
    }
    // #endregion
    if (!prep.bgr.empty()) {
        async_item_detector_.submitDetectFrame(prep.bgr.clone(), prep);
    }
}

void GestureApp::runTimedItemScan(const cv::Mat& frame, const FrameMeta& meta,
                                  const SessionGate& sg) {
    if (!itemInferActiveNow(sg, meta.timestamp_ms) || frame.empty()) {
        return;
    }
    if (!async_item_detector_.isReady()) {
        return;
    }

    std::vector<ItemDetection> items;
    DetectFramePrep item_prep;
    uint64_t seq = 0;
    if (async_item_detector_.consumeIfNew(items, item_prep, seq)) {
        mapItemDetectionsToFullFrame(items, item_prep, frame.cols, frame.rows);
        last_item_detections_ = item_stabilizer_.update(items, cfg_);
        if (cfg_.item_timed_scan_enabled && item_scan_scheduler_.scanning()) {
            item_scan_scheduler_.updateRunningSnapshot(
                filterItemsInInventoryRoi(last_item_detections_, frame.cols, frame.rows, cfg_));
        }
        session_.setLastItemDetections(last_item_detections_);
    }

    if (cfg_.item_defer_during_hand_inside && handInferBoostActive()) {
        return;
    }

    const bool hand_session =
        cfg_.item_infer_during_hand_session && session_.handItemInferActive(meta.timestamp_ms);
    int stride = std::max(1, cfg_.item_infer_stride);
    if (hand_session) {
        if (cfg_.item_cascade_infer_enabled &&
            last_fsm_state_ == InteractionFsmState::HandInsideTracking &&
            interaction_.sessionNearHandStreak() >= cfg_.item_cascade_near_hand_streak_min) {
            stride = std::max(1, cfg_.item_cascade_active_stride);
        } else if (cfg_.item_cascade_infer_enabled) {
            stride = std::max(1, cfg_.item_cascade_idle_stride);
        } else {
            stride = std::max(1, cfg_.item_hand_infer_stride);
        }
    }
    ++item_infer_counter_;
    if (item_infer_counter_ % stride == 0) {
        submitItemDetectFrame(frame);
    }
}

void GestureApp::finalizeTimedScanWindows(const FrameMeta& meta) {
    const int frame_w = meta.width > 0 ? meta.width : cfg_.capture_width;
    const int frame_h = meta.height > 0 ? meta.height : cfg_.capture_height;

    if (item_scan_scheduler_.consumeOpenSnapshotReady()) {
        const auto open_filtered = filterItemsInInventoryRoi(
            item_scan_scheduler_.openSnapshot(), frame_w, frame_h, cfg_);
        session_fusion_.setBeforeItems(open_filtered);
        if (!last_bgr_frame_.empty()) {
            session_replay_.saveOpenFrame(session_.sessionId(), last_bgr_frame_);
        }
        const std::string open_line = itemSnapshotToJsonl(
            session_.sessionId(), meta.timestamp_ms, "open_snapshot", open_filtered);
        std::cout << "[event] open_snapshot count=" << open_filtered.size()
                  << " session=" << session_.sessionId() << "\n";
        if (!cfg_.event_jsonl_path.empty()) {
            appendJsonlLine(cfg_.event_jsonl_path, open_line);
        }
        if (use_http_stream_) {
            http_stream_.pushEventJson(open_line);
        }
        interaction_.onDoorOpenProbe(session_.sessionId(), meta.timestamp_ms,
                                     item_scan_scheduler_.closedBaseline(),
                                     item_scan_scheduler_.openSnapshot());
        last_item_detections_ = interaction_.displayItems();
    }

    if (item_scan_scheduler_.consumeClosedBaselineReady()) {
        const auto& base = item_scan_scheduler_.closedBaseline();
        const auto after_filtered =
            filterItemsInInventoryRoi(base, frame_w, frame_h, cfg_);
        const std::string line = itemSnapshotToJsonl(session_.sessionId(), meta.timestamp_ms,
                                                     "closed_baseline", after_filtered);
        std::cout << "[event] closed_baseline count=" << after_filtered.size()
                  << " session=" << session_.sessionId() << "\n";
        if (!cfg_.event_jsonl_path.empty()) {
            appendJsonlLine(cfg_.event_jsonl_path, line);
        }
        if (use_http_stream_) {
            http_stream_.pushEventJson(line);
        }

        session_fusion_.setAfterItems(after_filtered);
        if (!last_bgr_frame_.empty()) {
            session_replay_.saveClosedFrame(session_.sessionId(), last_bgr_frame_);
        }
        bool fusion_inventory_updated = false;
        if (auto fused = session_fusion_.fuseAndApply(meta.timestamp_ms)) {
            InteractionRecord rec = *fused;
            fusion_inventory_updated =
                rec.confirmed &&
                (rec.confirmed->type == FridgeEventType::PutInConfirmed ||
                 rec.confirmed->type == FridgeEventType::TakeOutConfirmed) &&
                !rec.inventory_delta.empty();
            onInteractionRecord(std::move(rec));
        } else {
            std::cout << "[session_fusion] fuse skipped after closed_baseline session="
                      << session_.sessionId() << "\n";
        }

        const bool empty_scan = base.empty() || base.size() < 2;
        float avg_conf = 0.f;
        int low_conf_cnt = 0;
        for (const auto& d : base) {
            avg_conf += d.score;
            if (d.score < 0.35f) low_conf_cnt++;
        }
        if (!empty_scan && base.size() > 0) avg_conf /= static_cast<float>(base.size());
        const bool low_quality = empty_scan || avg_conf < 0.38f ||
                                 low_conf_cnt >= static_cast<int>(base.size()) / 2;

        if (cfg_.inventory_reconcile_on_closed_scan && !low_quality && !fusion_inventory_updated) {
            const ClosedBaselineResult closed = inventory_.applyClosedObservation(
                base, meta.timestamp_ms, session_.handSeenThisSession());
            for (const auto& c : closed.confirmed_from_pending) {
                std::cout << "[event] " << fridgeEventTypeName(c.type) << ":" << c.class_name
                          << " (closed_scan)\n";
                last_event_text_ = std::string(fridgeEventTypeName(c.type)) + ":" + c.class_name;
                if (use_http_stream_) {
                    InteractionRecord ir;
                    ir.session_id = session_.sessionId();
                    ir.timestamp_ms = meta.timestamp_ms;
                    ir.confirmed = c;
                    http_stream_.pushEventJson(interactionRecordToJsonl(ir));
                }
            }
            if (!closed.observation_deltas.empty() || !closed.confirmed_from_pending.empty()) {
                std::cout << "[inventory] closed_observation deltas="
                          << closed.observation_deltas.size() << " confirmed_pending="
                          << closed.confirmed_from_pending.size()
                          << " hand_session=" << (closed.session_had_hand ? "yes" : "no")
                          << " pending_left=" << closed.pending_remaining << "\n";
            }
            if (!closed.confirmed_from_pending.empty()) {
                // last_event_text_ already set from confirmation
            } else if (closed.pending_remaining > 0) {
                last_event_text_ = "await_closed_confirm";
            }
        } else if (cfg_.inventory_reconcile_on_closed_scan && low_quality) {
            std::cout << "[inventory] closed_scan skipped (quality gate) empty="
                      << (empty_scan ? 1 : 0) << " size=" << base.size()
                      << " avg_conf=" << avg_conf << " low_conf=" << low_conf_cnt << "\n";
            inventory_.confirmPendingFromClosedScanOnly(base);
        }
    }
}

void GestureApp::applyInventoryClosure(InteractionRecord& record) {
    if (!record.confirmed) {
        return;
    }
    const FridgeEventType t = record.confirmed->type;
    if (t == FridgeEventType::OrganizeConfirmed || t == FridgeEventType::HandInterference) {
        return;
    }

    std::string reason;
    if (shouldQueueForReview(record, cfg_.inventory_low_conf_threshold, reason)) {
        const std::string line = interactionRecordToJsonl(record);
        review_queue_.append(line, record.session_id, reason);
        inventory_.addNeedsReview(record);
        record.inventory_delta.clear();
        std::cout << "[inventory_closure] queued review reason=" << reason << "\n";
        return;
    }

    if (t == FridgeEventType::PutInConfirmed || t == FridgeEventType::TakeOutConfirmed) {
        if (!inventory_.tryApplyConfirmed(*record.confirmed, record.timestamp_ms,
                                          record.session_id, record.inventory_delta)) {
            const std::string line = interactionRecordToJsonl(record);
            review_queue_.append(line, record.session_id, "inventory_negative");
            inventory_.addNeedsReview(record);
            record.inventory_delta.clear();
        }
    }
}

void GestureApp::onInteractionRecord(InteractionRecord record) {
    if (record.confirmed &&
        (record.confirmed->type == FridgeEventType::PutInConfirmed ||
         record.confirmed->type == FridgeEventType::TakeOutConfirmed ||
         record.confirmed->type == FridgeEventType::NeedsReview)) {
        applyInventoryClosure(record);
    }

    const std::string line = interactionRecordToJsonl(record);
    std::cout << "[event] interaction " << line << "\n";
    if (!cfg_.event_jsonl_path.empty()) {
        appendJsonlLine(cfg_.event_jsonl_path, line);
    }
    session_replay_.saveEventJson(record.session_id, record, line);
    if (use_http_stream_) {
        http_stream_.pushEventJson(line);
    }
    if (record.confirmed) {
        last_event_text_ = fridgeEventTypeName(record.confirmed->type);
        if (!record.confirmed->class_name.empty()) {
            last_event_text_ += ":" + record.confirmed->class_name;
        }
    }
}

void GestureApp::runItemDetectionWhileClosed(const cv::Mat& frame, const FrameMeta& meta,
                                             const SessionGate& sg) {
    if (frame.empty() || !async_item_detector_.isReady()) {
        return;
    }
    if (!itemInferActiveNow(sg, meta.timestamp_ms)) {
        return;
    }

    if (item_scan_ready_ms_ == 0) {
        if (cfg_.item_timed_scan_enabled) {
            item_scan_ready_ms_ = meta.timestamp_ms;
        } else {
            item_scan_ready_ms_ = doorClosedForItemScan()
                                      ? meta.timestamp_ms
                                      : meta.timestamp_ms + cfg_.session_item_scan_delay_ms;
        }
    }

    std::vector<ItemDetection> items;
    DetectFramePrep item_prep;
    uint64_t seq = 0;
    if (async_item_detector_.consumeIfNew(items, item_prep, seq)) {
        const float pre_x1 = items.empty() ? -1.f : items.front().box.x1;
        const float pre_y1 = items.empty() ? -1.f : items.front().box.y1;
        mapItemDetectionsToFullFrame(items, item_prep, frame.cols, frame.rows);
        const float post_x1 = items.empty() ? -1.f : items.front().box.x1;
        const float post_y1 = items.empty() ? -1.f : items.front().box.y1;
        // #region agent log
        {
            std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
            _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"D\",\"location\":\"gesture_app.cpp:consumeIfNew_closed\","
                << "\"message\":\"item coord map\",\"data\":{\"count\":" << items.size()
                << ",\"pre_x1\":" << pre_x1 << ",\"pre_y1\":" << pre_y1
                << ",\"post_x1\":" << post_x1 << ",\"post_y1\":" << post_y1
                << ",\"offset_x\":" << item_prep.offset_x << ",\"offset_y\":" << item_prep.offset_y
                << ",\"to_map_x\":" << item_prep.to_map_x << ",\"to_map_y\":" << item_prep.to_map_y
                << ",\"full_w\":" << frame.cols << ",\"full_h\":" << frame.rows
                << "},\"timestamp\":"
                << std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count()
                << "}\n";
        }
        // #endregion
        last_item_detections_ = item_stabilizer_.update(items, cfg_);
        if (cfg_.item_timed_scan_enabled && item_scan_scheduler_.scanning()) {
            item_scan_scheduler_.updateRunningSnapshot(
                filterItemsInInventoryRoi(last_item_detections_, frame.cols, frame.rows, cfg_));
        }
        last_item_consumed_seq_ = seq;
        session_.setLastItemDetections(last_item_detections_);
    }

    if (meta.timestamp_ms < item_scan_ready_ms_) {
        return;
    }

    const int stride = doorClosedForItemScan()
                           ? std::max(1, cfg_.item_closed_infer_stride > 0
                                                ? cfg_.item_closed_infer_stride
                                                : cfg_.item_infer_stride)
                           : std::max(1, cfg_.item_infer_stride);
    ++item_infer_counter_;
    if (item_infer_counter_ % stride == 0) {
        submitItemDetectFrame(frame);
    }

    const int log_gap = std::max(500, cfg_.item_log_interval_ms);
    if (item_last_log_ms_ == 0 || meta.timestamp_ms - item_last_log_ms_ >= log_gap) {
        item_last_log_ms_ = meta.timestamp_ms;
        const std::string line =
            itemSnapshotToJsonl(session_.sessionId(), meta.timestamp_ms, "door_closed",
                                last_item_detections_);
        std::cout << "[event] item_snapshot tag=door_closed count=" << last_item_detections_.size()
                  << " max=" << async_item_detector_.lastMaxScore()
                  << " infer#" << async_item_detector_.inferCount()
                  << " session=" << session_.sessionId() << "\n";
        if (use_http_stream_) {
            http_stream_.pushEventJson(line);
        }
    }
}

void GestureApp::drawItemDetections(cv::Mat& vis_frame) const {
    if (!cfg_.draw_item_boxes) {
        return;
    }
    const auto visible = visibleItemsForDraw(last_item_detections_, cfg_);
    if (visible.empty()) {
        return;
    }
    drawItemBoxes(vis_frame, visible);
}

void GestureApp::resetInteractionOnDoorClose() {
    tracker_.clearAll();
    interaction_fsm_.reset();
    cached_tracks_.clear();
    last_det_high_.clear();
    last_mapped_high_.clear();
    last_hud_zone_ = HandZone::Unknown;
    last_hud_track_id_ = -1;
    last_fsm_state_ = InteractionFsmState::Idle;
}

void GestureApp::updateHttpStatus(const TrackInteractionUpdate* fsm_out,
                                  const SessionGate* gate_override) {
    if (!use_http_stream_) {
        return;
    }
    HttpMjpegWebStatus st;
    if (fsm_out) {
        st.fsm = interactionFsmStateName(fsm_out->state);
        st.gesture = fsm_out->gesture.type != GestureType::None
                         ? gestureTypeName(fsm_out->gesture.type)
                         : "";
        st.track_count = static_cast<int>(cached_tracks_.size());
        st.dwell_frames = fsm_out->inside_dwell_frames;
        st.motion_score = last_motion_score_;
    } else {
        st.fsm = "idle";
        st.track_count = 0;
        st.dwell_frames = 0;
        st.motion_score = 0.f;
    }
    const SessionGate sg = gate_override ? *gate_override : session_.gate();
    const bool item_active = itemInferActiveNow(sg, last_frame_ts_ms_);
    if (door_sensor_.active()) {
        st.door = doorStateName(door_sensor_.state());
    } else {
        st.door = "unavailable";
    }
    st.session_phase = sessionBootstrapPhaseName(sg.phase);
    st.hand_infer_active = sg.allow_hand_infer;
    st.item_infer_active = item_active;
    st.item_count = static_cast<int>(last_item_detections_.size());
    st.item_max_score = async_item_detector_.lastMaxScore();
    st.item_infer_count = static_cast<int>(async_item_detector_.inferCount());
    st.item_ready = async_item_detector_.isReady();
    st.infer_paused = !sg.allow_hand_infer && !item_active;
    if (item_active) {
        st.fsm = "item_scan";
        st.last_event = "item_scan:" + std::to_string(st.item_count);
    } else if (!sg.allow_gesture_candidates && sg.allow_hand_infer) {
        st.last_event = sessionBootstrapPhaseName(sg.phase);
    } else {
        st.last_event = last_event_text_;
    }
    st.inventory_json = inventory_.itemsJson();
    st.recent_confirmed_json = inventory_.recentConfirmedJson();
    st.pending_review = inventory_.totalPendingCount() + review_queue_.count();
    st.review_queue_count = review_queue_.count();
    st.review_queue_json = review_queue_.entriesJson(20);
    st.detect_quality_preset = cfg_.detect_quality_preset;
    st.detect_max_width = cfg_.detect_max_width;
    st.item_detect_max_width = cfg_.item_detect_max_width;
    http_stream_.setWebStatus(st);
}

void GestureApp::feedHandHeldSession(const FrameMeta& meta,
                                     const TrackInteractionUpdate& fsm_out) {
    if (!cfg_.hand_held_infer_enabled || !cfg_.item_detector_enabled) {
        return;
    }
    if (!session_.handItemInferActive(meta.timestamp_ms)) {
        return;
    }
    if (!fsm_out.has_fsm_hand_box) {
        return;
    }
    interaction_.onHandHeldFrame(meta.timestamp_ms, fsm_out.fsm_hand_box,
                                 fsm_out.active_track_id, last_item_detections_,
                                 meta.width, meta.height);
}

void GestureApp::finalizeStreamFrame(cv::Mat& vis_frame) {
    if (door_sensor_.active()) {
        const std::string door_txt =
            std::string("door=") + doorStateName(door_sensor_.state());
        if (stream_status_line1_.find("door=") == std::string::npos) {
            stream_status_line1_ = door_txt + " | " + stream_status_line1_;
        }
        cv::putText(vis_frame, door_txt, cv::Point(12, 56), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    kCyan, 2);
    } else if (cfg_.door_sensor_enabled) {
        cv::putText(vis_frame, "door=unavailable", cv::Point(12, 56), cv::FONT_HERSHEY_SIMPLEX,
                    0.65, kRed, 2);
    }
    if (cfg_.stream_enabled && !last_event_text_.empty()) {
        cv::putText(vis_frame, last_event_text_, cv::Point(12, vis_frame.rows - 16),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, kGreen, 2);
    }
}

void GestureApp::emitFsmEvent(const TrackInteractionUpdate& fsm_out, int64_t timestamp_ms,
                              const HandTrack* hand, const cv::Mat& frame) {
    const bool events_only = cfg_.log_quiet && !cfg_.post_log_verbose;
    const Rect2f hand_box =
        fsm_out.has_fsm_hand_box ? fsm_out.fsm_hand_box : handBoxFromTrack(hand);
    const int fsm_track_id = fsm_out.active_track_id;

    if (fsm_out.lifecycle == InteractionLifecycle::HandEnter) {
        session_.onHandEnter(timestamp_ms);
        interaction_.onHandEnter(timestamp_ms, hand_box, fsm_track_id);
        if (events_only) {
            std::cout << "[event] hand_enter id=" << fsm_out.active_track_id << "\n";
        }
        if (gate_.acceptLifecycle(fsm_out.lifecycle, fsm_out.active_track_id, timestamp_ms)) {
            auto e = gate_.consumePending();
            e.session_id = session_.sessionId();
            if (hand) {
                e.hand = hand->last;
            }
            pushHttpEvent(e);
            if (on_event_) {
                on_event_(e);
            }
        }
    }

    if (fsm_out.lifecycle == InteractionLifecycle::HandLeave) {
        session_.onHandLeave(timestamp_ms);
        interaction_.onHandLeave(timestamp_ms, hand_box, fsm_track_id);
        if (events_only) {
            std::cout << "[event] hand_leave id=" << fsm_out.active_track_id
                      << " dwell=" << fsm_out.inside_dwell_frames << "\n";
        }
        if (gate_.acceptLifecycle(fsm_out.lifecycle, fsm_out.active_track_id, timestamp_ms)) {
            auto e = gate_.consumePending();
            e.session_id = session_.sessionId();
            if (hand) {
                e.hand = hand->last;
            }
            pushHttpEvent(e);
            if (on_event_) {
                on_event_(e);
            }
        }
    }

    if (fsm_out.gesture.type != GestureType::None && session_.gate().allow_gesture_candidates &&
        gate_.accept(fsm_out.gesture, timestamp_ms, true)) {
        auto e = gate_.consumePending();
        e.session_id = session_.sessionId();
        CandidateInfo candidate;
        candidate.type = e.type;
        candidate.gesture = e.gesture;
        candidate.track_id = e.track_id;
        candidate.confidence = e.confidence;
        session_fusion_.onCandidate(candidate);
        interaction_.onGestureCandidate(e);
        last_event_text_ = gestureTypeName(e.gesture);
        if (events_only) {
            std::cout << "[event] " << gestureTypeName(e.gesture) << " id=" << e.track_id
                      << "\n";
        }
        tracker_.resetGestureState(e.track_id);
        pushHttpEvent(e);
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

bool GestureApp::handInferBoostActive() const {
    switch (last_fsm_state_) {
        case InteractionFsmState::HandInsideTracking:
        case InteractionFsmState::HandApproach:
        case InteractionFsmState::HandLeaving:
            return true;
        default:
            break;
    }
    const int miss_limit = std::max(1, cfg_.rknn_state_limit);
    for (const auto& t : cached_tracks_) {
        if (t.zone == HandZone::Inside && t.missed_frames <= miss_limit) {
            return true;
        }
    }
    return false;
}

void GestureApp::submitHandDetectFrame(const cv::Mat& frame) {
    DetectFramePrep prep = buildDetectFramePrep(frame, cfg_);
    if (!prep.bgr.empty()) {
        async_detector_.submitDetectFrame(prep.bgr.clone(), prep);
    }
}

bool GestureApp::shouldSubmitInfer(const cv::Mat& frame) {
    last_motion_score_ = roiMotionScore(frame);
    const bool has_track = tracker_.hasLiveTrack();
    const bool motion_wake =
        cfg_.infer_motion_wake && last_motion_score_ >= cfg_.motion_wakeup_threshold;

    const int idle_stride = std::max(1, cfg_.infer_stride_idle);
    const int active_stride = std::max(1, cfg_.infer_stride_active);
    const int track_stride = std::max(1, cfg_.infer_stride_track);
    const int inside_stride = std::max(1, cfg_.infer_stride_inside);

    const int frame_id = submit_counter_++;
    if (handInferBoostActive()) {
        const bool run = (frame_id % inside_stride == 0);
        if (run) {
            last_rknn_submit_tag_ = "hand";
            effective_infer_stride_ = inside_stride;
        }
        return run;
    }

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

bool GestureApp::doorClosedForItemScan() const {
    return cfg_.item_detector_enabled && door_sensor_.active() &&
           door_sensor_.state() == DoorState::Closed;
}

bool GestureApp::itemInferActiveNow(const SessionGate& sg, int64_t timestamp_ms) const {
    if (!cfg_.item_detector_enabled) {
        return false;
    }
    if (cfg_.item_timed_scan_enabled) {
        const DoorState door =
            door_sensor_.active() ? door_sensor_.state() : DoorState::Unknown;
        if (item_scan_scheduler_.allowItemInfer(timestamp_ms, door)) {
            return true;
        }
        if (cfg_.item_continuous_scan_enabled && doorClosedForItemScan()) {
            return true;
        }
        if (cfg_.item_infer_during_hand_session && door == DoorState::Open &&
            session_.handItemInferActive(timestamp_ms)) {
            return true;
        }
        return false;
    }
    return sg.allow_item_infer;
}

SessionGate GestureApp::adjustSessionGate(SessionGate sg, const FrameMeta& meta, DoorState door) {
    if (cfg_.item_timed_scan_enabled) {
        item_scan_scheduler_.tick(meta.timestamp_ms);
        finalizeTimedScanWindows(meta);
        if (item_scan_scheduler_.allowItemInfer(meta.timestamp_ms, door)) {
            sg.allow_item_infer = true;
        } else if (cfg_.item_infer_during_hand_session && door == DoorState::Open &&
                   session_.handItemInferActive(meta.timestamp_ms)) {
            sg.allow_item_infer = true;
        }
        if (door == DoorState::Open && !item_scan_scheduler_.allowHandInfer(meta.timestamp_ms, door)) {
            sg.allow_hand_infer = false;
            sg.allow_gesture_candidates = false;
        }
    }
    const DoorState effective_door =
        door_sensor_.active() ? door_sensor_.state() : door;
    if (cfg_.item_continuous_scan_enabled && cfg_.item_detector_enabled &&
        effective_door == DoorState::Closed) {
        sg.allow_item_infer = true;
    }
    // #region agent log
    {
        static int64_t last_gate_log_ms = 0;
        if (meta.timestamp_ms - last_gate_log_ms >= 2000) {
            last_gate_log_ms = meta.timestamp_ms;
            std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
            _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"C\",\"location\":\"gesture_app.cpp:adjustSessionGate\","
                << "\"message\":\"session gate\",\"data\":{\"allow_item_infer\":" << (sg.allow_item_infer ? 1 : 0)
                << ",\"allow_hand_infer\":" << (sg.allow_hand_infer ? 1 : 0)
                << ",\"door\":" << static_cast<int>(door)
                << ",\"continuous_scan\":" << (cfg_.item_continuous_scan_enabled ? 1 : 0)
                << "},\"timestamp\":"
                << std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count()
                << "}\n";
        }
    }
    // #endregion
    return sg;
}

void GestureApp::updatePreHandStreamStatus(DoorState door, const SessionGate& sg,
                                           int64_t timestamp_ms) {
    (void)door;
    if (door_sensor_.active()) {
        stream_status_line1_ = std::string("door=") + doorStateName(door_sensor_.state());
    } else {
        stream_status_line1_ = "door=unavailable";
    }
    const bool item_active = itemInferActiveNow(sg, timestamp_ms);
    if (item_active) {
        stream_status_line2_ = std::string("item_scan n=") +
                               std::to_string(last_item_detections_.size());
        if (cfg_.item_timed_scan_enabled && item_scan_scheduler_.scanning()) {
            stream_status_line2_ += " | " + std::string(item_scan_scheduler_.phaseName());
        }
    } else {
        stream_status_line2_ = std::string("phase=") + sessionBootstrapPhaseName(sg.phase);
        if (!sg.allow_hand_infer && !item_active) {
            stream_status_line2_ += " | infer=paused";
        }
    }
    // #region agent log
    {
        static int64_t last_hud_log_ms = 0;
        if (timestamp_ms - last_hud_log_ms >= 2000) {
            last_hud_log_ms = timestamp_ms;
            std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
            _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"C\",\"location\":\"gesture_app.cpp:updatePreHandStreamStatus\","
                << "\"message\":\"stream hud\",\"data\":{\"item_active\":" << (item_active ? 1 : 0)
                << ",\"door_closed_scan\":" << (doorClosedForItemScan() ? 1 : 0)
                << ",\"allow_item_infer\":" << (sg.allow_item_infer ? 1 : 0)
                << ",\"sensor_door\":" << static_cast<int>(door_sensor_.active()
                                                               ? door_sensor_.state()
                                                               : DoorState::Unknown)
                << ",\"line2\":\"" << stream_status_line2_ << "\"},\"timestamp\":"
                << std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count()
                << "}\n";
        }
    }
    // #endregion
}

bool GestureApp::processAsyncHandDetect(const cv::Mat& frame, const FrameMeta& meta) {
    HandDetectResult det;
    DetectFramePrep det_prep;
    uint64_t seq = 0;
    if (!async_detector_.consumeIfNew(det, det_prep, seq)) {
        cached_tracks_ = tracker_.update(frame, {}, {}, meta.width, meta.height, false);
        return false;
    }

    ++infer_frame_count_;
    last_consumed_seq_ = seq;
    const int raw_high = static_cast<int>(det.high.size());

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
    if (cfg_.debug_draw_pipeline) {
        debug_roi_high_ = det.high;
    }

    AppConfig filter_cfg = cfg_;
    const RoiMotionState* motion_ptr = nullptr;
    // Static hands fail motion overlap; only gate idle discovery, not active interaction.
    const bool motion_gate =
        last_motion_score_ < cfg_.motion_wakeup_threshold && !handInferBoostActive() &&
        !tracker_.hasLiveTrack();
    if (motion_gate) {
        filter_cfg.box_motion_overlap_min = 0.06f;
        motion_ptr = &motion_state_;
    }
    filterHandDetections(det.high, meta.width, meta.height, filter_cfg, motion_ptr);
    filterHandDetections(det.low, meta.width, meta.height, filter_cfg, motion_ptr);
    const int after_sanity_high = static_cast<int>(det.high.size());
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
                    const float roi_ov = detectRoiOverlap(b, frame.cols, frame.rows, cfg_);
                    std::cout << "[post] det" << i << " score=" << det.high[i].score << " xyxy=("
                              << b.x1 << "," << b.y1 << "," << b.x2 << "," << b.y2
                              << ") roi_ov=" << roi_ov << "\n";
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
    last_det_prep_ = det_prep;
    cached_tracks_ = tracker_.update(frame, det.high, det.low, meta.width, meta.height, true);

    if (!cfg_.log_quiet || cfg_.post_log_verbose) {
        if (det.high.empty()) {
            ++hand_zero_det_streak_;
            if (hand_zero_det_streak_ == 1 || hand_zero_det_streak_ == cfg_.rknn_show_limit) {
                std::cout << "[detect] RKNN empty x" << hand_zero_det_streak_ << " async#"
                          << async_detector_.inferCount() << "\n";
            }
        } else {
            if (hand_zero_det_streak_ > 0) {
                std::cout << "[detect] RKNN hand back after " << hand_zero_det_streak_
                          << " empty inferences\n";
            }
            hand_zero_det_streak_ = 0;
        }
    }
    return true;
}

std::vector<HandTrack> GestureApp::buildHandDrawList(const FrameMeta& meta,
                                                     bool new_rknn) const {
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
                           const Rect2f b = t.has_smoothed_box ? t.smoothed_box : t.last.box;
                           if (!handCenterInDetectRoi(b, meta.width, meta.height, cfg_)) {
                               return true;
                           }
                           return detectRoiOverlap(b, meta.width, meta.height, cfg_) <=
                                  cfg_.roi_outside_overlap;
                       }),
        draw_list.end());
    draw_list.erase(
        std::remove_if(draw_list.begin(), draw_list.end(),
                       [&](const HandTrack& t) {
                           return t.age_frames < cfg_.track_min_display_frames ||
                                  !t.has_smoothed_box;
                       }),
        draw_list.end());
    draw_list.erase(
        std::remove_if(draw_list.begin(), draw_list.end(),
                       [&](const HandTrack& t) {
                           return t.rknn_missed > cfg_.rknn_show_limit ||
                                  t.quality == TrackQuality::Stale ||
                                  t.quality == TrackQuality::Lost;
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
    if (primary && primary->rknn_missed > cfg_.rknn_show_limit) {
        draw_list.clear();
    }
    return draw_list;
}

void GestureApp::drawHandVisualization(cv::Mat& vis_frame,
                                       const std::vector<HandTrack>& draw_list,
                                       const HandTrack* primary, bool new_rknn) {
    if (cfg_.draw_detection_boxes && last_det_prep_.map_w > 0) {
        drawDetectPrepRegion(vis_frame, last_det_prep_);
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
    if (cfg_.debug_draw_pipeline) {
        return;
    }
    for (const auto& t : draw_list) {
        const auto& b = t.has_smoothed_box ? t.smoothed_box : t.last.box;
        const int thickness = (primary && primary->id == t.id) ? 3 : 2;
        const cv::Scalar color = colorForQuality(t.quality);
        cv::rectangle(vis_frame, cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y1)),
                      cv::Point(static_cast<int>(b.x2), static_cast<int>(b.y2)), color, thickness);
        std::ostringstream label;
        label.precision(2);
        label << std::fixed << "hand " << t.last.score << " " << trackQualityName(t.quality)
              << " " << handZoneName(t.zone);
        cv::putText(vis_frame, label.str(),
                    cv::Point(static_cast<int>(b.x1), std::max(20, static_cast<int>(b.y1) - 6)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.65, color, 2);
    }
}

TrackInteractionUpdate GestureApp::processInteractionFsm(cv::Mat& vis_frame,
                                                         const FrameMeta& meta) {
    HandFsmMotionContext motion_ctx;
    motion_ctx.roi_motion_score = last_motion_score_;
    const HandTrack* motion_track = resolveInteractionHand(
        cached_tracks_, vis_frame.cols, vis_frame.rows, interaction_fsm_.activeTrackId(), nullptr,
        cfg_);
    if (motion_track) {
        const Rect2f box =
            motion_track->has_smoothed_box ? motion_track->smoothed_box : motion_track->last.box;
        motion_ctx.active_box_motion =
            boxMotionOverlap(box, vis_frame.cols, vis_frame.rows, motion_state_);
    }
    const auto fsm_out = interaction_fsm_.update(cached_tracks_, vis_frame.cols, vis_frame.rows,
                                                 motion_ctx);
    last_fsm_state_ = fsm_out.state;

    const HandTrack* fsm_hand = nullptr;
    for (const auto& t : cached_tracks_) {
        if (t.id == fsm_out.active_track_id) {
            fsm_hand = &t;
            break;
        }
    }
    if (!fsm_hand) {
        fsm_hand = pickStableTrack(cached_tracks_, vis_frame.cols, vis_frame.rows, cfg_);
    }

    if (fsm_out.lifecycle == InteractionLifecycle::HandEnter) {
        last_event_text_ = "hand_enter";
    } else if (fsm_out.lifecycle == InteractionLifecycle::HandLeave) {
        last_event_text_ = "hand_leave";
        if (fsm_out.gesture.type != GestureType::None && fsm_hand) {
            const auto& b = fsm_hand->last.box;
            cv::putText(vis_frame, gestureTypeName(fsm_out.gesture.type),
                        cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y2) + 20),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, kGreen, 2);
        }
    }
    emitFsmEvent(fsm_out, meta.timestamp_ms, fsm_hand, vis_frame);
    return fsm_out;
}

void GestureApp::updateHandStreamHud(cv::Mat& vis_frame, const TrackInteractionUpdate& fsm_out,
                                     const HandTrack* primary) {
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
            << " dwell=" << fsm_out.inside_dwell_frames << " miss=" << primary->missed_frames
            << " rknn_miss=" << primary->rknn_missed << " trk=" << cached_tracks_.size()
            << " det=" << last_det_high_.size() << " rknn=" << last_rknn_submit_tag_
            << " mot=" << last_motion_score_ << " async#" << async_detector_.inferCount();
        if (cfg_.show_window) {
            cv::putText(vis_frame, hud.str(), cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                        kYellow, 2);
        }
        std::ostringstream s1;
        s1 << "id=" << primary->id << " zone=" << handZoneName(primary->zone)
           << " fsm=" << interactionFsmStateName(fsm_out.state)
           << " dwell=" << fsm_out.inside_dwell_frames;
        std::ostringstream s2;
        s2 << "trk=" << cached_tracks_.size() << " det=" << last_det_high_.size() << " mot="
           << std::fixed << std::setprecision(3) << last_motion_score_;
        stream_status_line1_ = s1.str();
        stream_status_line2_ = s2.str();
        return;
    }
    std::ostringstream hud;
    hud << "fsm=" << interactionFsmStateName(fsm_out.state) << " trk=" << cached_tracks_.size()
        << " det=" << last_det_high_.size() << " rknn=" << last_rknn_submit_tag_
        << " mot=" << last_motion_score_ << " scan/" << cfg_.infer_stride_idle
        << " async#" << async_detector_.inferCount();
    if (cfg_.show_window) {
        cv::putText(vis_frame, hud.str(), cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    kYellow, 2);
    }
    std::ostringstream s1;
    s1 << "fsm=" << interactionFsmStateName(fsm_out.state) << " trk=" << cached_tracks_.size()
       << " det=" << last_det_high_.size();
    std::ostringstream s2;
    s2 << "mot=" << std::fixed << std::setprecision(3) << last_motion_score_
       << " rknn=" << last_rknn_submit_tag_;
    stream_status_line1_ = s1.str();
    stream_status_line2_ = s2.str();
}

bool GestureApp::runOnce(cv::Mat& vis_frame) {
    pollHttpCommands();

    cv::Mat frame;
    FrameMeta meta;
    if (!source_->grab(frame, meta)) {
        return false;
    }
    last_bgr_frame_ = frame.clone();
    last_frame_ts_ms_ = meta.timestamp_ms;

    vis_frame = frame;
    drawInteractionRoi(vis_frame, cfg_);
    pollDoorAndSession(meta.timestamp_ms);

    DoorState door = DoorState::Unknown;
    if (door_sensor_.active()) {
        door = door_sensor_.state();
    }

    SessionGate sg = adjustSessionGate(session_.gate(), meta, door);
    last_session_gate_ = sg;

    runInteractionPipeline(frame, meta);

    if (!sg.allow_hand_infer) {
        if (itemInferActiveNow(sg, meta.timestamp_ms)) {
            runItemDetectionWhileClosed(frame, meta, sg);
        }
        drawItemDetections(vis_frame);
        updatePreHandStreamStatus(door, sg, meta.timestamp_ms);
        finalizeStreamFrame(vis_frame);
        updateHttpStatus(nullptr, &sg);
        pushStream(vis_frame);
        return true;
    }

    if (cfg_.infer_enabled && shouldSubmitInfer(frame)) {
        submitHandDetectFrame(frame);
    }

    if (itemInferActiveNow(sg, meta.timestamp_ms)) {
        runItemDetectionWhileClosed(frame, meta, sg);
    }

    drawItemDetections(vis_frame);
    updatePreHandStreamStatus(door, sg, meta.timestamp_ms);

    if (!cfg_.infer_enabled) {
        finalizeStreamFrame(vis_frame);
        updateHttpStatus(nullptr, &sg);
        pushStream(vis_frame);
        return true;
    }

    const bool new_rknn = processAsyncHandDetect(frame, meta);

    if (cfg_.draw_raw_decode_only) {
        drawInteractionRoi(vis_frame, cfg_);
        drawDetBoxes(vis_frame, last_raw_decode_, kRed, 2, "raw");
        cv::putText(vis_frame, "RAW DECODE ONLY (no roi/sanity/tracker)", cv::Point(12, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, kYellow, 2);
        pushStream(vis_frame);
        return true;
    }

    const std::vector<HandTrack> draw_list = buildHandDrawList(meta, new_rknn);
    const HandTrack* primary = pickPrimaryTrack(draw_list, meta.width, meta.height, cfg_);
    drawHandVisualization(vis_frame, draw_list, primary, new_rknn);
    const TrackInteractionUpdate fsm_out = processInteractionFsm(vis_frame, meta);
    feedHandHeldSession(meta, fsm_out);
    updateHandStreamHud(vis_frame, fsm_out, primary);

    finalizeStreamFrame(vis_frame);
    updateHttpStatus(&fsm_out, &last_session_gate_);
    pushStream(vis_frame);
    return true;
}

void GestureApp::shutdown() {
    async_detector_.stop();
    async_item_detector_.stop();
    PostprocessExecutor::instance().stop();
    NpuExecutor::instance().stop();
    PreprocessExecutor::instance().stop();
    http_stream_.stop();
    udp_stream_.close();
    if (source_) {
        source_->close();
    }
}

}  // namespace fridge
