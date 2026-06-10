#pragma once

#include <string>

namespace fridge {

struct AppConfig {
    std::string model_path = "models/hand_rk3566_fp16.rknn";
    int input_width = 416;
    int input_height = 416;
    float conf_threshold = 0.42f;
    float low_track_threshold = 0.20f;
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
    float track_low_max_area_growth = 1.15f;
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
    std::string rknn_bbox_format = "cxcywh";
    std::string rknn_input_debug_path;
    int rknn_input_debug_interval = 0;
    std::string detect_submit_debug_path;
    int detect_log_interval = 0;
    int infer_stride = 8;
    int infer_stride_active = 2;
    int infer_stride_idle = 6;
    int infer_stride_track = 1;
    /** RKNN every N frames while hand is inside ROI / FSM interaction (overrides track stride). */
    int infer_stride_inside = 1;
    int infer_backoff_after = 30;
    float roi_motion_threshold = 20.f;
    float motion_wakeup_threshold = 0.01f;
    float motion_roi_y_expand = 0.15f;
    bool infer_motion_wake = true;
    bool infer_motion_gated = false;
    int rknn_state_limit = 5;
    int rknn_show_limit = 6;
    int rknn_lost_limit = 10;
    float track_smooth_alpha = 0.65f;
    std::string visual_tracker = "lk";
    int visual_fail_limit = 8;
    bool detect_roi_filter = true;
    float detect_roi_margin = 0.10f;
    float detect_roi_overlap_min = 0.14f;
    bool track_require_roi = true;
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
    int track_hold_frames = 18;
    int track_min_display_frames = 3;
    /** Min RKNN score to spawn a new hand track (reduces false positives). */
    float track_spawn_min_score = 0.55f;
    /** Below this IoU vs prediction, RKNN box replaces EMA-smoothed track (corrects drift). */
    float track_rknn_snap_iou = 0.40f;
    /** Use Kalman prediction (not history-only) for det-to-track association. */
    bool track_kalman_assoc = true;
    int track_max_missed_frames = 45;
    float track_iou_thresh = 0.18f;
    float track_center_match_thresh = 0.65f;
    int max_display_hands = 1;
    bool debug_draw_pipeline = false;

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
    std::string window_title = "hand_fridge";
    bool infer_enabled = true;

    bool stream_enabled = false;
    std::string stream_mode = "http_mjpeg";
    std::string stream_host = "192.168.1.20";
    std::string stream_bind_host = "0.0.0.0";
    int stream_port = 5000;
    int stream_http_port = 8080;
    int stream_width = 960;
    int stream_height = 540;
    int stream_fps = 15;
    int stream_jpeg_quality = 82;
    int stream_bitrate_kbps = 2000;
    std::string stream_encoder = "mpp";
    /** Redraw status/event on stream frame after resize (readable in browser). */
    bool stream_readable_hud = true;

    bool invert_y_axis = false;
    // Legacy cyan rect; kept in sync with detect_roi when only roi_inner_* is set in JSON.
    float roi_inner_x_min = 0.16f;
    float roi_inner_x_max = 0.96f;
    float roi_inner_y_min = 0.34f;
    float roi_inner_y_max = 0.99f;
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
    int min_track_frames = 4;
    int dwell_frames = 8;
    int track_stable_min_age = 4;
    int track_stable_max_miss = 2;
    float roi_inside_overlap = 0.30f;
    float roi_outside_overlap = 0.05f;
    int fsm_enter_inside_frames = 5;
    int fsm_exit_outside_frames = 3;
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
    float gesture_confidence = 0.5f;
    int event_cooldown_ms = 1200;
    bool require_hand_leave = false;
    std::string event_jsonl_path = "logs/hand_events.jsonl";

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
    int session_item_confirm_ms = 1500;
    int session_item_scan_delay_ms = 800;
    /** Max retries when before_confirm quality gate fails (same delay each). */
    int session_before_confirm_max_retries = 4;
    /** Min aggregated infer frames on closed baseline for before_confirm. */
    int session_before_min_aggregate_frames = 2;
    /** Max age of closed baseline when seeding session before_items (0 = closed_scan + 60s). */
    int session_before_baseline_max_age_ms = 0;
    /** Door open shorter than this with no hand → session_cancel (not session_end). */
    int session_min_open_duration_ms = 800;
    /** Re-open within this window after cancel reuses the same session_id. */
    int session_merge_window_ms = 1500;
    bool item_detector_enabled = true;
    std::string item_model_path = "models/new_box_best_rk3566.rknn";
    float item_conf_threshold = 0.10f;
    float item_nms_threshold = 0.50f;
    /** YOLO data.yaml (names: [...]) or one-class-name-per-line text file. */
    std::string item_class_names_path = "config/new_box_data.yaml";
    int item_max_detections = 24;
    std::string item_rknn_output_layout = "ch-major";
    std::string item_rknn_bbox_format = "cxcywh";
    /** Max BGR width before RKNN letterbox (0 = use detect_max_width). */
    int item_detect_max_width = 1280;
    /** Min box side in pixels for item decode filter. */
    int item_min_box_px = 8;
    /** EMA blend for stable item boxes (0..1, higher = snappier). */
    float item_smooth_alpha = 0.45f;
    /** Keep showing a track for this many missed infer frames. */
    int item_hold_frames = 6;
    /** Consecutive hits before a new item is shown. */
    int item_stable_min_hits = 1;
    /** IOU threshold to match detections across frames. */
    float item_iou_match_thresh = 0.30f;
    /** ROI tiled infer (SAHI-style) for higher small-object recall. */
    bool item_tile_enabled = false;
    int item_tile_rows = 1;
    int item_tile_cols = 1;
    float item_tile_overlap = 0.20f;
    /** Coarse CPU tile selection before RKNN (high-recall cascade). */
    bool item_tile_select_enabled = true;
    int item_tile_select_top_k = 3;
    float item_tile_select_min_score = 0.18f;
    bool item_tile_force_touched = true;
    /** Every N closed scans run full tile grid RKNN (0 = disable periodic fallback). */
    int item_tile_full_fallback_every = 10;
    /** Stricter NMS when merging multi-tile detections (0 = use min(item_nms, 0.35)). */
    float item_tile_nms_threshold = 0.35f;
    /** IOS match threshold for SAHI-style greedy-NMM across tiles (default 0.5). */
    float item_tile_ios_threshold = 0.50f;
    /** Expand ratio for cluster-merging fragmented tile detections on one object. */
    float item_tile_cluster_expand = 0.45f;
    /** IOS threshold for multi-frame scan-window clustering (0 = use item_tile_ios_threshold). */
    float item_scan_match_ios_thresh = 0.45f;
    /** 关门后持续物品识别；false 时仅在关门 timed_scan 窗口内推理。 */
    bool item_continuous_scan_enabled = false;
    /** Open: 1s item scan then hands; closed: baseline window for inventory reconcile. */
    bool item_timed_scan_enabled = true;
    int item_closed_scan_duration_ms = 10000;
    /** <=0 禁用开门扫物（before 用上次关门 baseline）。 */
    int item_open_scan_duration_ms = 0;
    /** Delay after hand_leave before after_candidate snapshot (ms). */
    int session_item_after_delay_ms = 500;
    bool item_diff_use_iou = true;
    float item_diff_iou_thresh = 0.30f;
    /** Scan-window cluster: min detections matched (class+IoU) across frames. */
    int item_scan_cluster_min_hits = 2;
    /** Scan-window cluster: min average confidence to become stable snapshot item. */
    float item_scan_cluster_min_avg_conf = 0.22f;
    /** Scan-window cluster: min peak confidence in any frame. */
    float item_scan_cluster_min_max_conf = 0.28f;
    std::string inventory_json_path = "data/inventory.json";
    std::string review_queue_path = "data/review_queue.jsonl";
    std::string session_replay_dir = "logs/sessions";
    /** Below this, confirmed put/take goes to review queue instead of inventory. */
    float inventory_low_conf_threshold = 0.65f;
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
    /** No-hand closed scan: set qty to observed count (not increment-only). */
    bool inventory_closed_scan_sync_qty = true;
    /** Item RKNN while hand is in ROI during open-door session (after 1s open scan). */
    bool item_infer_during_hand_session = false;
    int item_hand_infer_stride = 3;
    /** 2025-style cascade: boost item infer only when hand inside + near_hand_streak. */
    bool item_cascade_infer_enabled = true;
    int item_cascade_near_hand_streak_min = 2;
    int item_cascade_active_stride = 4;
    int item_cascade_idle_stride = 8;
    /** Pause item tile RKNN while hand FSM is approach/inside/leaving (frees NPU for hand). */
    bool item_defer_during_hand_inside = true;
    /** Count-based diff for hand before/after snapshots (less false removal from occlusion). */
    bool item_hand_diff_use_iou = false;
    /** Multi-frame item-on-hand at hand enter / leave (lifecycle). */
    bool hand_held_infer_enabled = true;
    int hand_held_sample_frames = 6;
    int hand_held_vote_min = 3;
    float hand_held_min_item_score = 0.40f;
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
    /** Min stride for item infer while hand FSM boost active (when defer is off). */
    int item_hand_boost_infer_stride = 8;
    /** Min score to draw item boxes (can be lower than item_conf_threshold). */
    float item_draw_min_score = 0.10f;
    /** JSONL item_snapshot log interval while door closed (ms). */
    int item_log_interval_ms = 2000;
    /** Min score to emit confirmed inventory event (weighted fusion). */
    float fusion_confirm_threshold = 0.75f;
    /** final_conf >= this with gesture-aligned put/take → auto_confirm. */
    float fusion_auto_confirm_threshold = 0.40f;
    /** final_conf < this → force needs_review. */
    float fusion_force_review_threshold = 0.20f;
    /** Min item detection score in before/after for auto_confirm. */
    float fusion_item_quality_min_score = 0.10f;
    /** Strong tier: score >= this participates in auto inventory diff. */
    float item_strong_min_score = 0.40f;
    /** Weak tier: score >= this but < strong is review evidence only. */
    float item_weak_min_score = 0.20f;
    /**
     * Item_delta without gesture: final_conf >= this → auto_confirm put/take.
     * 0 = always needs_review (no item-only auto confirm).
     */
    float fusion_item_only_auto_confirm_threshold = 0.40f;
    /** Baseline stable tier (multi-frame aggregate; diff allowed). */
    float baseline_stable_min_avg_conf = 0.22f;
    float baseline_stable_min_max_conf = 0.28f;
    /** Baseline inventory-safe tier (auto put/take / closed sync). */
    int baseline_inventory_safe_min_items = 1;
    float baseline_inventory_safe_min_avg_conf = 0.35f;
    float baseline_inventory_safe_min_max_conf = 0.40f;
    /** Min score to queue needs_review instead of ignore. */
    float fusion_review_threshold = 0.45f;
    /** After hand_leave, aggregate this many item snapshots before diff/fusion. */
    int item_snapshot_aggregate_frames = 3;
    bool draw_item_boxes = true;

    /** Interaction-time evidence buffer (cache key frames, batch infer after hand leave). */
    bool interaction_evidence_enabled = true;
    int interaction_evidence_cache_ms = 50;
    int interaction_evidence_batch_infer_max = 5;
    int interaction_evidence_post_leave_ms = 500;
    int interaction_evidence_ring_capacity = 12;
    int interaction_evidence_inside_dwell_frames = 8;

    /** Segmented infer pipeline benchmark (queue/pre/npu/post/total ms). */
    bool infer_pipeline_benchmark_enabled = true;
    int infer_pipeline_benchmark_log_interval_ms = 5000;
    int infer_pipeline_benchmark_window = 32;
};

bool loadConfig(const std::string& path, AppConfig& out);
/** Load main JSON, optional config/local.json overlay, then finalizeAppConfig. */
bool loadAppConfig(const std::string& path, AppConfig& out);
/** Sync legacy fields, apply quality preset, disable empty debug paths. */
void finalizeAppConfig(AppConfig& cfg);
void logLoadedConfig(const std::string& path, const AppConfig& cfg);

}  // namespace fridge
