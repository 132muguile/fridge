#include "fridge/core/config.hpp"

#include <fstream>
#include <iostream>
#include <sstream>

namespace fridge {
namespace {

bool parseBool(const std::string& v, bool& out) {
    if (v == "true" || v == "1") {
        out = true;
        return true;
    }
    if (v == "false" || v == "0") {
        out = false;
        return true;
    }
    return false;
}

std::string trim(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string unquote(const std::string& s) {
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::string normalizeJsonToken(std::string s) {
    s = trim(s);
    while (!s.empty() && s.back() == ',') {
        s.pop_back();
        s = trim(s);
    }
    s = unquote(s);
    return trim(s);
}

}  // namespace

bool loadConfig(const std::string& path, AppConfig& out) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }

    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '{' || line[0] == '}' || line[0] == '#') {
            continue;
        }

        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }

        std::string key = normalizeJsonToken(line.substr(0, colon));
        std::string val = normalizeJsonToken(line.substr(colon + 1));
        if (key.empty()) {
            continue;
        }
        try {
            if (key == "model_path") out.model_path = val;
            else if (key == "input_width") out.input_width = std::stoi(val);
            else if (key == "input_height") out.input_height = std::stoi(val);
            else if (key == "conf_threshold") out.conf_threshold = std::stof(val);
            else if (key == "low_track_threshold") out.low_track_threshold = std::stof(val);
            else if (key == "nms_threshold") out.nms_threshold = std::stof(val);
            else if (key == "yolo_min_box_px") out.yolo_min_box_px = std::stoi(val);
            else if (key == "yolo_min_area_ratio") out.yolo_min_area_ratio = std::stof(val);
            else if (key == "yolo_max_area_ratio") {
                out.yolo_max_area_ratio = std::stof(val);
                if (out.box_max_area_ratio > out.yolo_max_area_ratio) {
                    out.box_max_area_ratio = out.yolo_max_area_ratio;
                }
            }
            else if (key == "box_max_area_ratio") out.box_max_area_ratio = std::stof(val);
            else if (key == "box_max_width_ratio") out.box_max_width_ratio = std::stof(val);
            else if (key == "box_max_height_ratio") out.box_max_height_ratio = std::stof(val);
            else if (key == "box_min_aspect_ratio") out.box_min_aspect_ratio = std::stof(val);
            else if (key == "box_max_aspect_ratio") out.box_max_aspect_ratio = std::stof(val);
            else if (key == "box_motion_overlap_min") out.box_motion_overlap_min = std::stof(val);
            else if (key == "track_low_max_area_growth") out.track_low_max_area_growth = std::stof(val);
            else if (key == "track_display_max_width_ratio")
                out.track_display_max_width_ratio = std::stof(val);
            else if (key == "track_display_max_height_ratio")
                out.track_display_max_height_ratio = std::stof(val);
            else if (key == "box_sanity_enable") parseBool(val, out.box_sanity_enable);
            else if (key == "detect_roi_crop") parseBool(val, out.detect_roi_crop);
            else if (key == "detect_center_y_min") out.detect_center_y_min = std::stof(val);
            else if (key == "detect_max_width") out.detect_max_width = std::stoi(val);
            else if (key == "detect_quality_preset") out.detect_quality_preset = val;
            else if (key == "rknn_letterbox") parseBool(val, out.rknn_letterbox);
            else if (key == "rknn_rga_preprocess") parseBool(val, out.rknn_rga_preprocess);
            else if (key == "rknn_input_rgb") parseBool(val, out.rknn_input_rgb);
            else if (key == "rknn_output_layout") out.rknn_output_layout = val;
            else if (key == "rknn_bbox_format") out.rknn_bbox_format = val;
            else if (key == "rknn_input_debug_path") out.rknn_input_debug_path = val;
            else if (key == "rknn_input_debug_interval") out.rknn_input_debug_interval = std::stoi(val);
            else if (key == "detect_submit_debug_path") out.detect_submit_debug_path = val;
            else if (key == "detect_log_interval") out.detect_log_interval = std::stoi(val);
            else if (key == "infer_stride") {
                out.infer_stride = std::stoi(val);
                if (out.infer_stride_active <= 0) {
                    out.infer_stride_active = out.infer_stride;
                }
            }
            else if (key == "infer_stride_active") out.infer_stride_active = std::stoi(val);
            else if (key == "infer_stride_idle") out.infer_stride_idle = std::stoi(val);
            else if (key == "infer_stride_track") out.infer_stride_track = std::stoi(val);
            else if (key == "infer_stride_inside") out.infer_stride_inside = std::stoi(val);
            else if (key == "infer_backoff_after") out.infer_backoff_after = std::stoi(val);
            else if (key == "roi_motion_threshold") out.roi_motion_threshold = std::stof(val);
            else if (key == "motion_wakeup_threshold") out.motion_wakeup_threshold = std::stof(val);
            else if (key == "motion_roi_y_expand") out.motion_roi_y_expand = std::stof(val);
            else if (key == "infer_motion_wake") parseBool(val, out.infer_motion_wake);
            else if (key == "infer_motion_gated") parseBool(val, out.infer_motion_gated);
            else if (key == "rknn_state_limit") out.rknn_state_limit = std::stoi(val);
            else if (key == "rknn_show_limit") out.rknn_show_limit = std::stoi(val);
            else if (key == "rknn_lost_limit") out.rknn_lost_limit = std::stoi(val);
            else if (key == "track_smooth_alpha") out.track_smooth_alpha = std::stof(val);
            else if (key == "visual_tracker") out.visual_tracker = val;
            else if (key == "visual_fail_limit") out.visual_fail_limit = std::stoi(val);
            else if (key == "detect_roi_filter") parseBool(val, out.detect_roi_filter);
            else if (key == "detect_roi_margin") out.detect_roi_margin = std::stof(val);
            else if (key == "detect_roi_overlap_min") out.detect_roi_overlap_min = std::stof(val);
            else if (key == "track_require_roi") parseBool(val, out.track_require_roi);
            else if (key == "draw_detection_boxes") parseBool(val, out.draw_detection_boxes);
            else if (key == "track_debug_log") parseBool(val, out.track_debug_log);
            else if (key == "log_quiet") parseBool(val, out.log_quiet);
            else if (key == "post_log_verbose") parseBool(val, out.post_log_verbose);
            else if (key == "infer_submit_log") parseBool(val, out.infer_submit_log);
            else if (key == "post_log_interval") out.post_log_interval = std::stoi(val);
            else if (key == "decode_debug_dump") parseBool(val, out.decode_debug_dump);
            else if (key == "decode_debug_interval") out.decode_debug_interval = std::stoi(val);
            else if (key == "decode_debug_top_n") out.decode_debug_top_n = std::stoi(val);
            else if (key == "draw_raw_decode_only") parseBool(val, out.draw_raw_decode_only);
            else if (key == "track_hold_frames") out.track_hold_frames = std::stoi(val);
            else if (key == "track_min_display_frames") out.track_min_display_frames = std::stoi(val);
            else if (key == "track_spawn_min_score") out.track_spawn_min_score = std::stof(val);
            else if (key == "track_rknn_snap_iou") out.track_rknn_snap_iou = std::stof(val);
            else if (key == "track_kalman_assoc") parseBool(val, out.track_kalman_assoc);
            else if (key == "track_max_missed_frames") out.track_max_missed_frames = std::stoi(val);
            else if (key == "track_iou_thresh") out.track_iou_thresh = std::stof(val);
            else if (key == "track_center_match_thresh") out.track_center_match_thresh = std::stof(val);
            else if (key == "max_display_hands") out.max_display_hands = std::stoi(val);
            else if (key == "debug_draw_pipeline") parseBool(val, out.debug_draw_pipeline);
            else if (key == "camera_device") out.camera_device = val;
            else if (key == "camera_index") out.camera_index = std::stoi(val);
            else if (key == "camera_id") {
                out.camera_id = std::stoi(val);
                out.camera_index = out.camera_id;
            }
            else if (key == "capture_width") out.capture_width = std::stoi(val);
            else if (key == "capture_height") out.capture_height = std::stoi(val);
            else if (key == "capture_fps") out.capture_fps = std::stoi(val);
            else if (key == "pixel_format") out.pixel_format = val;
            else if (key == "video_path") out.video_path = val;
            else if (key == "show_window") parseBool(val, out.show_window);
            else if (key == "display_max_width") out.display_max_width = std::stoi(val);
            else if (key == "window_title") out.window_title = val;
            else if (key == "infer_enabled") parseBool(val, out.infer_enabled);
            else if (key == "stream_enabled") parseBool(val, out.stream_enabled);
            else if (key == "stream_mode") out.stream_mode = val;
            else if (key == "stream_host") out.stream_host = val;
            else if (key == "stream_bind_host") out.stream_bind_host = val;
            else if (key == "stream_http_port") out.stream_http_port = std::stoi(val);
            else if (key == "stream_port") out.stream_port = std::stoi(val);
            else if (key == "stream_width") out.stream_width = std::stoi(val);
            else if (key == "stream_height") out.stream_height = std::stoi(val);
            else if (key == "stream_fps") out.stream_fps = std::stoi(val);
            else if (key == "stream_jpeg_quality") out.stream_jpeg_quality = std::stoi(val);
            else if (key == "stream_bitrate_kbps") out.stream_bitrate_kbps = std::stoi(val);
            else if (key == "stream_encoder") out.stream_encoder = val;
            else if (key == "stream_readable_hud") parseBool(val, out.stream_readable_hud);
            else if (key == "preview_only") {
                bool preview = false;
                if (parseBool(val, preview) && preview) {
                    out.infer_enabled = false;
                }
            }
            else if (key == "skip_frames") out.skip_frames = std::stoi(val);
            else if (key == "invert_y_axis") parseBool(val, out.invert_y_axis);
            else if (key == "roi_inner_x_min") {
                out.roi_inner_x_min = std::stof(val);
                out.detect_roi_x_min = out.roi_inner_x_min;
            } else if (key == "roi_inner_x_max") {
                out.roi_inner_x_max = std::stof(val);
                out.detect_roi_x_max = out.roi_inner_x_max;
            } else if (key == "roi_inner_y_min") {
                out.roi_inner_y_min = std::stof(val);
                out.detect_roi_y_min = out.roi_inner_y_min;
            } else if (key == "roi_inner_y_max") {
                out.roi_inner_y_max = std::stof(val);
                out.detect_roi_y_max = out.roi_inner_y_max;
            } else if (key == "detect_roi_x_min") out.detect_roi_x_min = std::stof(val);
            else if (key == "detect_roi_x_max") out.detect_roi_x_max = std::stof(val);
            else if (key == "detect_roi_y_min") out.detect_roi_y_min = std::stof(val);
            else if (key == "detect_roi_y_max") out.detect_roi_y_max = std::stof(val);
            else if (key == "entry_boundary_x_min") out.entry_boundary_x_min = std::stof(val);
            else if (key == "entry_boundary_x_max") out.entry_boundary_x_max = std::stof(val);
            else if (key == "entry_boundary_y_min") out.entry_boundary_y_min = std::stof(val);
            else if (key == "entry_boundary_y_max") out.entry_boundary_y_max = std::stof(val);
            else if (key == "inside_roi_x_min") out.inside_roi_x_min = std::stof(val);
            else if (key == "inside_roi_x_max") out.inside_roi_x_max = std::stof(val);
            else if (key == "inside_roi_y_min") out.inside_roi_y_min = std::stof(val);
            else if (key == "inside_roi_y_max") out.inside_roi_y_max = std::stof(val);
            else if (key == "fsm_cross_inward_dy_min") out.fsm_cross_inward_dy_min = std::stof(val);
            else if (key == "item_roi_x_min") out.item_roi_x_min = std::stof(val);
            else if (key == "item_roi_x_max") out.item_roi_x_max = std::stof(val);
            else if (key == "item_roi_y_min") out.item_roi_y_min = std::stof(val);
            else if (key == "item_roi_y_max") out.item_roi_y_max = std::stof(val);
            else if (key == "item_roi_margin") out.item_roi_margin = std::stof(val);
            else if (key == "item_detect_roi_crop") parseBool(val, out.item_detect_roi_crop);
            else if (key == "inventory_roi_x_min") out.inventory_roi_x_min = std::stof(val);
            else if (key == "inventory_roi_x_max") out.inventory_roi_x_max = std::stof(val);
            else if (key == "inventory_roi_y_min") out.inventory_roi_y_min = std::stof(val);
            else if (key == "inventory_roi_y_max") out.inventory_roi_y_max = std::stof(val);
            else if (key == "inventory_roi_overlap_min")
                out.inventory_roi_overlap_min = std::stof(val);
            else if (key == "roi_outer_y_max") out.roi_outer_y_max = std::stof(val);
            else if (key == "min_track_frames") out.min_track_frames = std::stoi(val);
            else if (key == "dwell_frames") {
                out.dwell_frames = std::stoi(val);
                out.fsm_dwell_inside_frames = out.dwell_frames;
            }
            else if (key == "track_stable_min_age") out.track_stable_min_age = std::stoi(val);
            else if (key == "track_stable_max_miss") out.track_stable_max_miss = std::stoi(val);
            else if (key == "roi_inside_overlap") out.roi_inside_overlap = std::stof(val);
            else if (key == "roi_outside_overlap") out.roi_outside_overlap = std::stof(val);
            else if (key == "fsm_enter_inside_frames") out.fsm_enter_inside_frames = std::stoi(val);
            else if (key == "fsm_exit_outside_frames") out.fsm_exit_outside_frames = std::stoi(val);
            else if (key == "fsm_dwell_inside_frames") out.fsm_dwell_inside_frames = std::stoi(val);
            else if (key == "fsm_require_rknn_confirm") parseBool(val, out.fsm_require_rknn_confirm);
            else if (key == "fsm_enter_min_rknn_hits") out.fsm_enter_min_rknn_hits = std::stoi(val);
            else if (key == "fsm_static_roi_motion_max")
                out.fsm_static_roi_motion_max = std::stof(val);
            else if (key == "fsm_static_box_motion_min")
                out.fsm_static_box_motion_min = std::stof(val);
            else if (key == "fsm_static_exit_rknn_miss")
                out.fsm_static_exit_rknn_miss = std::stoi(val);
            else if (key == "fsm_static_low_motion_frames")
                out.fsm_static_low_motion_frames = std::stoi(val);
            else if (key == "gesture_confidence") out.gesture_confidence = std::stof(val);
            else if (key == "event_cooldown_ms") out.event_cooldown_ms = std::stoi(val);
            else if (key == "require_hand_leave") parseBool(val, out.require_hand_leave);
            else if (key == "event_jsonl_path") out.event_jsonl_path = val;
            else if (key == "door_sensor_enabled") parseBool(val, out.door_sensor_enabled);
            else if (key == "door_gpio_chip") out.door_gpio_chip = std::stoi(val);
            else if (key == "door_gpio_line") out.door_gpio_line = std::stoi(val);
            else if (key == "door_debounce_ms") out.door_debounce_ms = std::stoi(val);
            else if (key == "door_gate_infer") parseBool(val, out.door_gate_infer);
            else if (key == "door_sensor_required") parseBool(val, out.door_sensor_required);
            else if (key == "door_gpio_device") out.door_gpio_device = val;
            else if (key == "session_bootstrap_enabled") parseBool(val, out.session_bootstrap_enabled);
            else if (key == "session_hand_fallback") parseBool(val, out.session_hand_fallback);
            else if (key == "session_hand_end_stable_ms") out.session_hand_end_stable_ms = std::stoi(val);
            else if (key == "session_item_confirm_ms") out.session_item_confirm_ms = std::stoi(val);
            else if (key == "session_item_scan_delay_ms") out.session_item_scan_delay_ms = std::stoi(val);
            else if (key == "item_detector_enabled") parseBool(val, out.item_detector_enabled);
            else if (key == "item_model_path") out.item_model_path = val;
            else if (key == "item_conf_threshold") out.item_conf_threshold = std::stof(val);
            else if (key == "item_nms_threshold") out.item_nms_threshold = std::stof(val);
            else if (key == "item_class_names_path") out.item_class_names_path = val;
            else if (key == "item_max_detections") out.item_max_detections = std::stoi(val);
            else if (key == "item_rknn_output_layout") out.item_rknn_output_layout = val;
            else if (key == "item_rknn_bbox_format") out.item_rknn_bbox_format = val;
            else if (key == "item_detect_max_width") out.item_detect_max_width = std::stoi(val);
            else if (key == "item_min_box_px") out.item_min_box_px = std::stoi(val);
            else if (key == "item_smooth_alpha") out.item_smooth_alpha = std::stof(val);
            else if (key == "item_hold_frames") out.item_hold_frames = std::stoi(val);
            else if (key == "item_stable_min_hits") out.item_stable_min_hits = std::stoi(val);
            else if (key == "item_iou_match_thresh") out.item_iou_match_thresh = std::stof(val);
            else if (key == "item_tile_enabled") parseBool(val, out.item_tile_enabled);
            else if (key == "item_tile_rows") out.item_tile_rows = std::stoi(val);
            else if (key == "item_tile_cols") out.item_tile_cols = std::stoi(val);
            else if (key == "item_tile_overlap") out.item_tile_overlap = std::stof(val);
            else if (key == "item_continuous_scan_enabled") parseBool(val, out.item_continuous_scan_enabled);
            else if (key == "item_timed_scan_enabled") parseBool(val, out.item_timed_scan_enabled);
            else if (key == "item_closed_scan_duration_ms") out.item_closed_scan_duration_ms = std::stoi(val);
            else if (key == "item_open_scan_duration_ms") out.item_open_scan_duration_ms = std::stoi(val);
            else if (key == "session_item_after_delay_ms") out.session_item_after_delay_ms = std::stoi(val);
            else if (key == "item_diff_use_iou") parseBool(val, out.item_diff_use_iou);
            else if (key == "item_diff_iou_thresh") out.item_diff_iou_thresh = std::stof(val);
            else if (key == "inventory_json_path") out.inventory_json_path = val;
            else if (key == "inventory_reconcile_on_closed_scan")
                parseBool(val, out.inventory_reconcile_on_closed_scan);
            else if (key == "inventory_door_diff_update")
                parseBool(val, out.inventory_door_diff_update);
            else if (key == "inventory_missing_streak_clear")
                out.inventory_missing_streak_clear = std::stoi(val);
            else if (key == "inventory_conf_seen_boost") out.inventory_conf_seen_boost = std::stof(val);
            else if (key == "inventory_conf_miss_decay") out.inventory_conf_miss_decay = std::stof(val);
            else if (key == "inventory_confidence_floor") out.inventory_confidence_floor = std::stof(val);
            else if (key == "inventory_no_hand_scan_no_delete")
                parseBool(val, out.inventory_no_hand_scan_no_delete);
            else if (key == "item_infer_during_hand_session")
                parseBool(val, out.item_infer_during_hand_session);
            else if (key == "item_hand_infer_stride") out.item_hand_infer_stride = std::stoi(val);
            else if (key == "item_cascade_infer_enabled")
                parseBool(val, out.item_cascade_infer_enabled);
            else if (key == "item_cascade_near_hand_streak_min")
                out.item_cascade_near_hand_streak_min = std::stoi(val);
            else if (key == "item_cascade_active_stride")
                out.item_cascade_active_stride = std::stoi(val);
            else if (key == "item_cascade_idle_stride")
                out.item_cascade_idle_stride = std::stoi(val);
            else if (key == "item_defer_during_hand_inside")
                parseBool(val, out.item_defer_during_hand_inside);
            else if (key == "item_hand_diff_use_iou") parseBool(val, out.item_hand_diff_use_iou);
            else if (key == "hand_held_infer_enabled") parseBool(val, out.hand_held_infer_enabled);
            else if (key == "hand_held_sample_frames") out.hand_held_sample_frames = std::stoi(val);
            else if (key == "hand_held_vote_min") out.hand_held_vote_min = std::stoi(val);
            else if (key == "hand_held_min_item_score") out.hand_held_min_item_score = std::stof(val);
            else if (key == "hand_held_box_expand") out.hand_held_box_expand = std::stof(val);
            else if (key == "hand_held_min_iou") out.hand_held_min_iou = std::stof(val);
            else if (key == "hand_held_score_threshold") out.hand_held_score_threshold = std::stof(val);
            else if (key == "hand_held_leave_tail_ms") out.hand_held_leave_tail_ms = std::stoi(val);
            else if (key == "object_track_min_hits") out.object_track_min_hits = std::stoi(val);
            else if (key == "object_track_max_missed") out.object_track_max_missed = std::stoi(val);
            else if (key == "object_track_iou_match") out.object_track_iou_match = std::stof(val);
            else if (key == "item_infer_stride") out.item_infer_stride = std::stoi(val);
            else if (key == "item_closed_infer_stride") out.item_closed_infer_stride = std::stoi(val);
            else if (key == "item_draw_min_score") out.item_draw_min_score = std::stof(val);
            else if (key == "item_log_interval_ms") out.item_log_interval_ms = std::stoi(val);
            else if (key == "draw_item_boxes") parseBool(val, out.draw_item_boxes);
        } catch (const std::exception& e) {
            std::cerr << "[config] ignore invalid key=" << key << " val=" << val
                      << " err=" << e.what() << "\n";
        }
    }

    return true;
}

void logLoadedConfig(const std::string& path, const AppConfig& cfg) {
    std::cout << "[config] " << path << " log="
              << (cfg.log_quiet && !cfg.post_log_verbose ? "events-only" : "verbose") << "\n";
}

}  // namespace fridge
