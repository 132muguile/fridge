#pragma once

#include <future>
#include <memory>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/runtime/i_infer_engine.hpp"
#include "fridge/runtime/infer_pipeline_benchmark.hpp"
#include "fridge/runtime/rknn_preprocess.hpp"
#include "fridge/vision/hand_detect_result.hpp"
#include "fridge/vision/yolo_v8_decoder.hpp"

namespace fridge {

class HandDetector {
public:
    explicit HandDetector(const AppConfig& cfg);

    bool init();
    HandDetectResult detect(const cv::Mat& bgr);
    /** Preprocess + NPU (sync; legacy / detect()). */
    bool runInfer(const cv::Mat& bgr, InferOutput& output);
    /** Letterbox/RGA on PreprocessExecutor thread. */
    bool preprocessFrame(const cv::Mat& bgr, RknnPreprocessResult& prep, LetterboxMeta& letterbox);
    /** Enqueue NPU without blocking caller. */
    std::future<bool> runNpuAsync(const RknnPreprocessResult& prep, const LetterboxMeta& letterbox,
                                  InferOutput& output,
                                  const std::shared_ptr<InferStageTimings>& timings = nullptr);
    /** Decode/NMS (may run on PostprocessExecutor). */
    HandDetectResult decodeOutput(InferOutput output, int cols, int rows);

private:
    AppConfig cfg_;
    mutable std::mutex mutex_;
    std::unique_ptr<IInferEngine> engine_;
    YoloV8Decoder decoder_;
    bool ready_ = false;
    int infer_count_ = 0;
    bool last_had_dets_ = false;
    bool warned_dead_conf_ = false;
};

}  // namespace fridge
