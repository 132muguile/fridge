#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "fridge/runtime/i_infer_engine.hpp"
#include "fridge/vision/yolo_v8_decoder.hpp"

namespace fridge {

/** Fruit/item detector using a separate YOLOv8 RKNN model (640x640, multi-class). */
class ItemDetector {
public:
    bool init(const AppConfig& cfg);
    std::vector<ItemDetection> detect(const cv::Mat& bgr);
    /** ROI 2×2 tiled infer; outputs full-frame coordinates. */
    std::vector<ItemDetection> detectTiled(const cv::Mat& full_bgr);

    bool isReady() const { return ready_; }
    uint64_t inferCount() const { return infer_count_; }
    float lastMaxScore() const { return last_max_score_; }
    int lastDetCount() const { return last_det_count_; }

private:
    void applyDecodeLayout(InferOutput& output) const;
    std::string className(int class_id) const;
    std::vector<ItemDetection> detectOnMat(const cv::Mat& bgr, bool count_infer);

    AppConfig cfg_;
    std::unique_ptr<IInferEngine> engine_;
    YoloV8Decoder decoder_;
    std::vector<std::string> class_names_;
    bool enabled_ = false;
    bool ready_ = false;
    uint64_t infer_count_ = 0;
    float last_max_score_ = 0.f;
    int last_det_count_ = 0;
    bool warned_dead_conf_ = false;
};

}  // namespace fridge
