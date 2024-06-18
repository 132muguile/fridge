#pragma once

#include <string>

namespace fridge {

struct AppConfig {
    std::string model_path = "models/best.rknn";
    int input_width = 640;
    int input_height = 640;
    float conf_threshold = 0.30f;
    float low_track_threshold = 0.10f;
    float nms_threshold = 0.35f;
    int yolo_min_box_px = 12;
    float yolo_min_area_ratio = 0.0003f;
    float yolo_max_area_ratio = 0.30f;
    float box_max_area_ratio = 0.30f;
    float box_max_width_ratio = 0.45f;
    float box_max_height_ratio = 0.45f;
    float box_min_aspect_ratio = 0.4f;
    float box_max_aspect_ratio = 3.5f;
    float box_motion_overlap_min = 0.f;
    float track_low_max_area_growth = 1.35f;
    float track_display_max_width_ratio = 0.32f;
    float track_display_max_height_ratio = 0.38f;
    bool box_sanity_enable = true;
    bool detect_roi_crop = true;
    float detect_center_y_min = 0.40f;
    int detect_max_width = 640;
    /** eco | balanced | high — overrides detect_max_width on load / HTTP switch. */
    std::string detect_quality_preset = "balanced";
    bool rknn_letterbox = true;
    bool rknn_rga_preprocess = true;
    bool rknn_input_rgb = true;
    std::string rknn_output_layout = "ch-major";
    std::string rknn_bbox_format = "auto";
    std::string rknn_input_debug_path = "logs/rknn_input.ppm";
    int rknn_input_debug_interval = 1;
    std::string detect_submit_debug_path = "logs/detect_submit.ppm";
    int detect_log_interval = 30;
    int infer_stride = 3;
    int infer_stride_active = 3;
    int infer_stride_idle = 8;
    int infer_stride_track = 5;
    /** RKNN every N frames while hand is inside ROI / FSM interaction (overrides track stride). */
    int infer_stride_inside = 1;
    int infer_backoff_after = 30;
    float roi_motion_threshold = 20.f;
    float motion_wakeup_threshold = 0.01f;
    float motion_roi_y_expand = 0.15f;
    bool infer_motion_wake = true;
    bool infer_motion_gated = false;
    int rknn_state_limit = 12;
    int rknn_show_limit = 14;
    int rknn_lost_limit = 10;
    float track_smooth_alpha = 0.35f;
    std::string visual_tracker = "lk";
    int visual_fail_limit = 15;
    bool detect_roi_filter = true;
    float detect_roi_margin = 0.10f;
    float detect_roi_overlap_min = 0.20f;
    bool track_require_roi = false;
    bool draw_detection_boxes = true;
    bool track_debug_log = false;
    bool log_quiet = true;
    bool post_log_verbose = false;
    bool infer_submit_log = false;
    int post_log_interval = 0;
    bool decode_debug_dump = false;
    int decode_debug_interval = 30;
    int decode_debug_top_n = 5;
    bool draw_raw_decode_only = false;
    int track_hold_frames = 25;
    int track_min_display_frames = 1;
    /** Min RKNN score to spawn a new hand track (reduces false positives). */
    float track_spawn_min_score = 0.48f;
    /** Below this IoU vs prediction, RKNN box replaces EMA-smoothed track (corrects drift). */
    float track_rknn_snap_iou = 0.40f;
    /** Use Kalman prediction (not history-only) for det-to-track association. */
    bool track_kalman_assoc = true;
    int track_max_missed_frames = 45;
    float track_iou_thresh = 0.18f;
    float track_center_match_thresh = 0.65f;
    int max_display_hands = 3;
    bool debug_draw_pipeline = true;

    // IMX415 on LubanCat: /dev/video-camera0 -> video11
    std::string camera_device = "/dev/video-camera0";
    int camera_index = 11;
    int camera_id = 11;
    int capture_width = 1920;
    int capture_height = 1080;
    int capture_fps = 25;
    std::string pixel_format = "NV12";

    std::string video_path;
    int skip_frames = 0;

    bool show_window = true;
    int display_max_width = 1280;
    std::string window_title = "IMX415 Preview";
    bool infer_enabled = true;

    bool stream_enabled = false;
    std::string stream_mode = "http_mjpeg";
    std::string stream_host = "192.168.1.100";
    std::string stream_bind_host = "127.0.0.1";
    int stream_port = 5000;
    int stream_http_port = 8080;
    int stream_width = 640;
    int stream_height = 360;
    int stream_fps = 10;
    int stream_jpeg_quality = 75;
    int stream_bitrate_kbps = 2000;
    std::string stream_encoder = "mpp";
    /** Redraw status/event on stream frame after resize (readable in browser). */
    bool stream_readable_hud = true;

    bool invert_y_axis = false;
    // Legacy cyan rect; kept in sync with detect_roi when only roi_inner_* is set in JSON.
    float roi_inner_x_min = 0.16f;
    float roi_inner_x_max = 0.96f;
    float roi_inner_y_min = 0.42f;
    float roi_inner_y_max = 0.92f;
    float roi_outer_y_max = 0.44f;
    /** Broad hand-detection crop/filter area (normalized 0..1). */
    float detect_roi_x_min = 0.16f;
    float detect_roi_x_max = 0.96f;
    float detect_roi_y_min = 0.34f;
    float detect_roi_y_max = 0.99f;
    /** Narrow band at fridge door opening — HandApproach target. */
    float entry_boundary_x_min = 0.20f;
    float entry_boundary_x_max = 0.90f;
    float entry_boundary_y_min = 0.34f;
    float entry_boundary_y_max = 0.44f;
    /** True fridge interior — hand_enter / HandInsideTracking. */
    float inside_roi_x_min = 0.24f;
    float inside_roi_x_max = 0.86f;
    float inside_roi_y_min = 0.46f;
    float inside_roi_y_max = 0.90f;
    /** Min normalized inward cy delta (approach→inside) before hand_enter. */
    float fsm_cross_inward_dy_min = 0.02f;
    /** Item RKNN tile crop / non-tile prep (independent of hand detect_roi). */
    float item_roi_x_min = 0.18f;
    float item_roi_x_max = 0.92f;
    float item_roi_y_min = 0.38f;
    float item_roi_y_max = 0.95f;
    float item_roi_margin = 0.08f;
    bool item_detect_roi_crop = true;
    /** Closed-door inventory baseline: only items overlapping this region count. */
    float inventory_roi_x_min = 0.26f;
    float inventory_roi_x_max = 0.82f;
    float inventory_roi_y_min = 0.48f;
    float inventory_roi_y_max = 0.88f;
    float inventory_roi_overlap_min = 0.25f;
    int min_track_frames = 6;
    int dwell_frames = 10;
    int track_stable_min_age = 3;
    int track_stable_max_miss = 2;
    float roi_inside_overlap = 0.30f;
    float roi_outside_overlap = 0.05f;
    int fsm_enter_inside_frames = 5;
    int fsm_exit_outside_frames = 5;
    int fsm_dwell_inside_frames = 8;
    /** hand_enter requires consecutive RKNN-confirmed frames (rknn_missed==0), not tracker-only. */
    bool fsm_require_rknn_confirm = true;
    int fsm_enter_min_rknn_hits = 3;
    /** ROI motion below this is treated as static scene (cup/background false positives). */
    float fsm_static_roi_motion_max = 0.02f;
    /** Min box motion overlap when ROI is static; static boxes without this cannot enter/stay. */
    float fsm_static_box_motion_min = 0.05f;
    /** Inside tracking: static + rknn_missed>=this accelerates exit. */
    int fsm_static_exit_rknn_miss = 2;
    /** Consecutive static low-motion frames before forced outside sample in HandInsideTracking. */
    int fsm_static_low_motion_frames = 8;
    float gesture_confidence = 0.55f;
    int event_cooldown_ms = 1500;
    bool require_hand_leave = false;
    std::string event_jsonl_path;

    // Door magnet on LubanCat-1 40pin: GPIO1_B2 = chip 1 line 10 (physical pin 40).
    bool door_sensor_enabled = true;
    int door_gpio_chip = 1;
    int door_gpio_line = 10;
    int door_debounce_ms = 40;
    /** Skip RKNN/hand pipeline while door is closed. */
    bool door_gate_infer = true;
    /** Exit init if door_sensor_enabled but GPIO cannot be opened. */
    bool door_sensor_required = true;
    /** Optional override, e.g. "/dev/gpiochip1". */
    std::string door_gpio_device;
    std::string door_gpio_setup_script = "tools/setup_gpio_permissions.sh";

    /** Simulation bootstrap: boot idle -> first open/close item scan -> confirm -> gesture. */
    bool session_bootstrap_enabled = true;
    bool session_hand_fallback = false;
    int session_hand_end_stable_ms = 1500;
    int session_item_confirm_ms = 500;
    int session_item_scan_delay_ms = 400;
    bool item_detector_enabled = true;
    std::string item_model_path = "models/new_box_best_rk3566.rknn";
    float item_conf_threshold = 0.35f;
    float item_nms_threshold = 0.45f;
    /** YOLO data.yaml (names: [...]) or one-class-name-per-line text file. */
    std::string item_class_names_path = "config/new_box_data.yaml";
    int item_max_detections = 24;
    std::string item_rknn_output_layout = "ch-major";
    std::string item_rknn_bbox_format = "cxcywh";
    /** Max BGR width before RKNN letterbox (0 = use detect_max_width). */
    int item_detect_max_width = 960;
    /** Min box side in pixels for item decode filter. */
    int item_min_box_px = 8;
    /** EMA blend for stable item boxes (0..1, higher = snappier). */
    float item_smooth_alpha = 0.45f;
    /** Keep showing a track for this many missed infer frames. */
    int item_hold_frames = 10;
    /** Consecutive hits before a new item is shown. */
    int item_stable_min_hits = 2;
    /** IOU threshold to match detections across frames. */
    float item_iou_match_thresh = 0.30f;
    /** ROI tiled infer (SAHI-style) for higher small-object recall. */
    bool item_tile_enabled = true;
    int item_tile_rows = 2;
    int item_tile_cols = 2;
    float item_tile_overlap = 0.20f;
    /** 关门后持续物品识别（开门/手部阶段仍走 item_timed_scan 原逻辑）。 */
    bool item_continuous_scan_enabled = true;
    /** Open: 1s item scan then hands; closed: baseline window for inventory reconcile. */
    bool item_timed_scan_enabled = true;
    int item_closed_scan_duration_ms = 10000;
    int item_open_scan_duration_ms = 1000;
    /** Delay after hand_leave before after_candidate snapshot (ms). */
    int session_item_after_delay_ms = 500;
    bool item_diff_use_iou = true;
    float item_diff_iou_thresh = 0.30f;
    std::string inventory_json_path = "logs/inventory.json";
    /** After closed-door timed scan, set inventory counts from detections. */
    bool inventory_reconcile_on_closed_scan = true;
    /** Update inventory from open-door 1s scan diff (usually too early; keep false). */
    bool inventory_door_diff_update = false;
    int inventory_missing_streak_clear = 3;
    float inventory_conf_seen_boost = 0.12f;
    float inventory_conf_miss_decay = 0.08f;
    float inventory_confidence_floor = 0.25f;
    /** Without hand in session, closed scan may never decrement quantity. */
    bool inventory_no_hand_scan_no_delete = true;
    /** Item RKNN while hand is in ROI during open-door session (after 1s open scan). */
    bool item_infer_during_hand_session = true;
    int item_hand_infer_stride = 3;
    /** 2025-style cascade: boost item infer only when hand inside + near_hand_streak. */
    bool item_cascade_infer_enabled = true;
    int item_cascade_near_hand_streak_min = 2;
    int item_cascade_active_stride = 1;
    int item_cascade_idle_stride = 6;
    /** Pause item tile RKNN while hand FSM is approach/inside/leaving (frees NPU for hand). */
    bool item_defer_during_hand_inside = true;
    /** Count-based diff for hand before/after snapshots (less false removal from occlusion). */
    bool item_hand_diff_use_iou = false;
    /** Multi-frame item-on-hand at hand enter / leave (lifecycle). */
    bool hand_held_infer_enabled = true;
    int hand_held_sample_frames = 6;
    int hand_held_vote_min = 3;
    float hand_held_min_item_score = 0.35f;
    float hand_held_box_expand = 0.30f;
    float hand_held_min_iou = 0.08f;
    float hand_held_score_threshold = 0.42f;
    int hand_held_leave_tail_ms = 1200;
    int object_track_min_hits = 3;
    int object_track_max_missed = 15;
    float object_track_iou_match = 0.35f;
    /** RKNN infer every N frames while door is closed (legacy scan). */
    int item_infer_stride = 4;
    /** Door-closed continuous monitor infer stride (0 = use item_infer_stride). */
    int item_closed_infer_stride = 2;
    /** Min score to draw item boxes (can be lower than item_conf_threshold). */
    float item_draw_min_score = 0.10f;
    /** JSONL item_snapshot log interval while door closed (ms). */
    int item_log_interval_ms = 2000;
    bool draw_item_boxes = true;
};

bool loadConfig(const std::string& path, AppConfig& out);
void logLoadedConfig(const std::string& path, const AppConfig& cfg);

}  // namespace fridge
