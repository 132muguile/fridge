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
    bool rknn_letterbox = true;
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
    int infer_backoff_after = 30;
    float roi_motion_threshold = 20.f;
    float motion_wakeup_threshold = 0.01f;
    float motion_roi_y_expand = 0.15f;
    bool infer_motion_wake = true;
    bool infer_motion_gated = false;
    int rknn_state_limit = 12;
    int rknn_show_limit = 14;
    int rknn_lost_limit = 20;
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
    int track_hold_frames = 60;
    int track_min_display_frames = 1;
    int track_max_missed_frames = 120;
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

    bool invert_y_axis = false;
    // hand_fridge 交互区（归一化 0~1，青色矩形）
    float roi_inner_x_min = 0.16f;
    float roi_inner_x_max = 0.96f;
    float roi_inner_y_min = 0.34f;
    float roi_inner_y_max = 0.99f;
    float roi_outer_y_max = 0.35f;
    int min_track_frames = 6;
    int dwell_frames = 10;
    int track_stable_min_age = 3;
    int track_stable_max_miss = 2;
    float roi_inside_overlap = 0.30f;
    float roi_outside_overlap = 0.05f;
    int fsm_enter_inside_frames = 3;
    int fsm_exit_outside_frames = 5;
    int fsm_dwell_inside_frames = 8;
    float gesture_confidence = 0.55f;
    int event_cooldown_ms = 1500;
    bool require_hand_leave = false;
    std::string event_jsonl_path;
};

bool loadConfig(const std::string& path, AppConfig& out);
void logLoadedConfig(const std::string& path, const AppConfig& cfg);

}  // namespace fridge
