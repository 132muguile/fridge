#include "fridge/vision/hand_detector.hpp"

#include "fridge/vision/detection.hpp"

#include <algorithm>
#include <iostream>

#include "fridge/runtime/rknn/rknn_engine.hpp"
#include "fridge/vision/debug_image_save.hpp"

namespace fridge {
namespace {

bool layoutFromConfig(const std::string& mode, bool model_box_major, bool& box_major_out) {
    if (mode == "box-major" || mode == "box_major") {
        box_major_out = true;
        return true;
    }
    if (mode == "ch-major" || mode == "ch_major") {
        box_major_out = false;
        return true;
    }
    if (mode == "model" || mode.empty()) {
        std::cerr << "[HandDetector] rknn_output_layout=model is deprecated; use box-major or "
                     "ch-major (hand_rk3566_fp16 prefers box-major)\n";
        box_major_out = true;
        return true;
    }
    std::cerr << "[HandDetector] unknown rknn_output_layout=" << mode
              << " use box-major or ch-major\n";
    return false;
}

void applyOutputLayoutOverride(InferOutput& output, const AppConfig& cfg) {
    bool box_major = output.yolo.box_major_layout;
    if (layoutFromConfig(cfg.rknn_output_layout, output.yolo.box_major_layout, box_major)) {
        output.yolo.box_major_layout = box_major;
    }
}

void maybeSaveSubmitFrame(const cv::Mat& bgr, const AppConfig& cfg, int infer_count) {
    const std::string& path = cfg.detect_submit_debug_path;
    if (path.empty()) {
        return;
    }
    const int every = std::max(1, cfg.rknn_input_debug_interval);
    if (infer_count % every != 0) {
        return;
    }
    if (saveDebugImage(path, bgr, false)) {
        std::cout << "[HandDetector] saved submit frame " << bgr.cols << "x" << bgr.rows << " -> "
                  << path << "\n";
    }
}

}  // namespace

HandDetector::HandDetector(const AppConfig& cfg) : cfg_(cfg) {}

bool HandDetector::init() {
    engine_ = createRknnEngine(cfg_.model_path, cfg_);
    ready_ = engine_ && engine_->init();
    if (ready_) {
        const auto shape = engine_->inputShape();
        bool box_major = false;
        layoutFromConfig(cfg_.rknn_output_layout, false, box_major);
        std::cout << "[HandDetector] ready " << shape.width << "x" << shape.height
                  << " high>=" << cfg_.conf_threshold << " low>=" << cfg_.low_track_threshold
                  << " letterbox=" << (cfg_.rknn_letterbox ? "on" : "stretch")
                  << " rgb=" << (cfg_.rknn_input_rgb ? "on" : "bgr-as-input")
                  << " decode_layout=" << (box_major ? "box-major" : "ch-major") << std::endl;
    }
    return ready_;
}

HandDetectResult HandDetector::detect(const cv::Mat& bgr) {
    HandDetectResult result;
    if (!ready_ || bgr.empty()) {
        return result;
    }

    ++infer_count_;
    maybeSaveSubmitFrame(bgr, cfg_, infer_count_);

    InferOutput output;
    if (!engine_->run(bgr, output)) {
        return result;
    }

    applyOutputLayoutOverride(output, cfg_);

    const LayoutScoreProbe probe = decoder_.probeLayoutScores(output);
    result.ch_major_max = probe.ch_major_max;
    result.box_major_max = probe.box_major_max;
    result.tensor_max = probe.tensor_max;
    result.max_score = output.yolo.box_major_layout ? probe.box_major_max : probe.ch_major_max;

    // ch-major score channel dead-zero while geometry channels carry signal => broken RKNN export.
    if (!warned_dead_conf_ && probe.ch_major_max <= 0.f && probe.tensor_max > 1.5f) {
        warned_dead_conf_ = true;
        std::cerr << "[HandDetector] *** RKNN confidence channel is ALL ZERO (ch-major ch4) while "
                     "box channels have data (tensor_max=" << probe.tensor_max << "). The model "
                     "'" << cfg_.model_path << "' is mis-converted: the classification branch was "
                     "dropped. Decode cannot recover scores -- the .rknn must be re-exported. "
                     "Verify the ONNX conf channel with onnxruntime, then reconvert.\n";
    }

    if (cfg_.decode_debug_dump) {
        const int every = std::max(1, cfg_.decode_debug_interval);
        if (infer_count_ % every == 0) {
            decoder_.dumpCandidates(output, bgr.cols, bgr.rows,
                                    std::max(1, cfg_.decode_debug_top_n));
        }
    }

    const float max_area = std::min(cfg_.yolo_max_area_ratio, cfg_.box_max_area_ratio);
    const auto high_dets = decoder_.decode(output, bgr.cols, bgr.rows, cfg_.conf_threshold,
                                           cfg_.nms_threshold, cfg_.yolo_min_box_px,
                                           cfg_.yolo_min_area_ratio, max_area,
                                           cfg_.rknn_bbox_format);
    const auto low_dets = decoder_.decode(output, bgr.cols, bgr.rows, cfg_.low_track_threshold,
                                          cfg_.nms_threshold, cfg_.yolo_min_box_px,
                                          cfg_.yolo_min_area_ratio, max_area,
                                          cfg_.rknn_bbox_format);
    result.high.reserve(high_dets.size());
    for (const auto& d : high_dets) {
        result.high.push_back(toHandDetection(d));
    }
    result.low.reserve(low_dets.size());
    for (const auto& d : low_dets) {
        result.low.push_back(toHandDetection(d));
    }

    const int log_every = std::max(0, cfg_.detect_log_interval);
    const bool periodic = log_every > 0 && (infer_count_ % log_every == 0);
    const bool startup = infer_count_ <= 8;
    const bool zero_scores =
        probe.ch_major_max <= 1e-6f && probe.box_major_max <= 1e-6f;
    const bool layout_mismatch =
        std::abs(probe.ch_major_max - probe.box_major_max) > 0.15f &&
        (probe.ch_major_max < 0.05f || probe.box_major_max < 0.05f);
    const bool near_miss =
        result.high.empty() && result.max_score > 0.f && result.max_score < cfg_.conf_threshold;
    const bool state_change = result.high.empty() != last_had_dets_;
    bool log_infer = false;
    if (cfg_.log_quiet) {
        log_infer = false;
    } else {
        log_infer =
            periodic || startup || zero_scores || layout_mismatch || near_miss || state_change;
    }

    if (log_infer && !cfg_.log_quiet) {
        // verbose infer logs only with --verbose or log_quiet=false
        std::cout << "[HandDetector] infer#" << infer_count_ << " high=" << result.high.size()
                  << " low=" << result.low.size() << " max=" << result.max_score
                  << " ch_major_max=" << probe.ch_major_max
                  << " box_major_max=" << probe.box_major_max
                  << " tensor[" << probe.tensor_elems << "] min=" << probe.tensor_min
                  << " max=" << probe.tensor_max << " raw_cls@0 ch=" << probe.raw_cls_ch0
                  << " bm=" << probe.raw_cls_bm0
                  << " decode_layout="
                  << (output.yolo.box_major_layout ? "box-major" : "ch-major")
                  << " thr=" << cfg_.conf_threshold;
        if (layout_mismatch && cfg_.rknn_output_layout == "model") {
            std::cout << " [hint] set rknn_output_layout to layout with higher *_max";
        }
        if (zero_scores && probe.tensor_max <= 1e-6f) {
            std::cout << " [hint] tensor all ~0: RKNN run/input/preprocess";
        } else if (zero_scores) {
            std::cout << " [hint] tensor has signal but class scores ~0: layout/channel";
        }
        if (near_miss && !result.low.empty()) {
            std::cout << " low_assoc=" << result.low.size();
        }
        std::cout << std::endl;
    }
    last_had_dets_ = !result.high.empty();

    return result;
}

}  // namespace fridge
