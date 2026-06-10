#include "fridge/vision/hand_detector.hpp"

#include "fridge/vision/detection.hpp"

#include <algorithm>
#include <iostream>

#include "fridge/runtime/npu_executor.hpp"
#include "fridge/runtime/rknn/rknn_engine.hpp"
#include "fridge/vision/debug_image_save.hpp"
#include "fridge/vision/rknn_layout_utils.hpp"

namespace fridge {
namespace {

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
    engine_ = createRknnEngine(cfg_.model_path, cfg_, NpuExecutor::Priority::Hand);
    ready_ = engine_ && engine_->init();
    if (ready_) {
        const auto shape = engine_->inputShape();
        bool box_major = false;
        resolveRknnBoxMajorLayout(cfg_.rknn_output_layout, false, box_major, "HandDetector",
                                  RknnModelLayoutFallback::BoxMajor);
        std::cout << "[HandDetector] ready " << shape.width << "x" << shape.height
                  << " high>=" << cfg_.conf_threshold << " low>=" << cfg_.low_track_threshold
                  << " letterbox=" << (cfg_.rknn_letterbox ? "on" : "stretch")
                  << " rga=" << (cfg_.rknn_rga_preprocess ? "on" : "off")
                  << " rgb=" << (cfg_.rknn_input_rgb ? "on" : "bgr-as-input")
                  << " decode_layout=" << (box_major ? "box-major" : "ch-major") << std::endl;
    }
    return ready_;
}

bool HandDetector::runInfer(const cv::Mat& bgr, InferOutput& output) {
    if (!ready_ || bgr.empty()) {
        return false;
    }
    RknnPreprocessResult prep;
    LetterboxMeta letterbox;
    if (!preprocessFrame(bgr, prep, letterbox)) {
        return false;
    }
    auto* eng = dynamic_cast<RknnEngine*>(engine_.get());
    return eng && eng->runNpu(prep, letterbox, output);
}

bool HandDetector::preprocessFrame(const cv::Mat& bgr, RknnPreprocessResult& prep,
                                   LetterboxMeta& letterbox) {
    if (!ready_ || bgr.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++infer_count_;
    maybeSaveSubmitFrame(bgr, cfg_, infer_count_);
    auto* eng = dynamic_cast<RknnEngine*>(engine_.get());
    return eng && eng->preprocess(bgr, prep, letterbox);
}

std::future<bool> HandDetector::runNpuAsync(const RknnPreprocessResult& prep,
                                            const LetterboxMeta& letterbox, InferOutput& output,
                                            const std::shared_ptr<InferStageTimings>& timings) {
    std::promise<bool> broken;
    broken.set_value(false);
    if (!ready_) {
        return broken.get_future();
    }
    auto* eng = dynamic_cast<RknnEngine*>(engine_.get());
    if (!eng) {
        return broken.get_future();
    }
    return eng->runNpuAsync(prep, letterbox, output, timings);
}

HandDetectResult HandDetector::decodeOutput(InferOutput output, int cols, int rows) {
    HandDetectResult result;
    if (!ready_) {
        return result;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    applyRknnOutputLayout(output, cfg_.rknn_output_layout, output.yolo.box_major_layout,
                          "HandDetector", RknnModelLayoutFallback::BoxMajor);

    const LayoutScoreProbe probe = decoder_.probeLayoutScores(output);
    result.ch_major_max = probe.ch_major_max;
    result.box_major_max = probe.box_major_max;
    result.tensor_max = probe.tensor_max;
    result.max_score = output.yolo.box_major_layout ? probe.box_major_max : probe.ch_major_max;

    if (classificationChannelsDead(probe)) {
        warnRknnLayoutIssueOnce(warned_dead_conf_, "HandDetector", cfg_.model_path, probe,
                                RknnLayoutIssue::DeadClassification);
    }

    if (cfg_.decode_debug_dump) {
        const int every = std::max(1, cfg_.decode_debug_interval);
        if (infer_count_ % every == 0) {
            decoder_.dumpCandidates(output, cols, rows,
                                    std::max(1, cfg_.decode_debug_top_n));
        }
    }

    const float max_area = std::min(cfg_.yolo_max_area_ratio, cfg_.box_max_area_ratio);
    const auto high_dets = decoder_.decode(output, cols, rows, cfg_.conf_threshold,
                                           cfg_.nms_threshold, cfg_.yolo_min_box_px,
                                           cfg_.yolo_min_area_ratio, max_area,
                                           cfg_.rknn_bbox_format);
    const auto low_dets = decoder_.decode(output, cols, rows, cfg_.low_track_threshold,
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
        probe.ch_major_max <= kDeadClassScoreEpsilon && probe.box_major_max <= kDeadClassScoreEpsilon;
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

HandDetectResult HandDetector::detect(const cv::Mat& bgr) {
    HandDetectResult result;
    if (!ready_ || bgr.empty()) {
        return result;
    }
    InferOutput output;
    if (!runInfer(bgr, output)) {
        return result;
    }
    return decodeOutput(std::move(output), bgr.cols, bgr.rows);
}

}  // namespace fridge
