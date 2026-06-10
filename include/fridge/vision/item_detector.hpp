#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "fridge/runtime/i_infer_engine.hpp"
#include "fridge/runtime/infer_pipeline_benchmark.hpp"
#include "fridge/runtime/rknn_preprocess.hpp"
#include "fridge/vision/item_tiled_infer.hpp"
#include "fridge/vision/tile_selector.hpp"
#include "fridge/vision/yolo_v8_decoder.hpp"

namespace fridge {

/** Fruit/item detector using a separate YOLOv8 RKNN model (640x640, multi-class). */
class ItemDetector {
public:
    bool init(const AppConfig& cfg);
    std::vector<ItemDetection> detect(const cv::Mat& bgr);
    bool runInfer(const cv::Mat& bgr, InferOutput& output);
    bool preprocessFrame(const cv::Mat& bgr, RknnPreprocessResult& prep, LetterboxMeta& letterbox);
    std::future<bool> runNpuAsync(const RknnPreprocessResult& prep, const LetterboxMeta& letterbox,
                                  InferOutput& output,
                                  const std::shared_ptr<InferStageTimings>& timings = nullptr);
    std::vector<ItemDetection> decodeOutput(InferOutput output, int cols, int rows,
                                            bool count_infer);
    /** ROI 2×2 tiled infer; outputs full-frame coordinates. */
    std::vector<ItemDetection> detectTiled(const cv::Mat& full_bgr);
    /** Preprocess selected tiles + enqueue NPU (non-blocking decode). */
    bool beginTiledInfer(const cv::Mat& full_bgr, TiledInferBatch& batch,
                         const ItemTileSelectContext* tile_ctx = nullptr);
    /** Wait NPU, decode tiles, merge NMS. */
    std::vector<ItemDetection> finishTiledDecode(TiledInferBatch& batch, bool count_infer);

    bool isReady() const { return ready_; }
    uint64_t inferCount() const { return infer_count_; }
    float lastMaxScore() const { return last_max_score_; }
    int lastDetCount() const { return last_det_count_; }

private:
    void applyDecodeLayout(InferOutput& output) const;
    std::string className(int class_id) const;
    std::vector<ItemDetection> detectOnMat(const cv::Mat& bgr, bool count_infer);

    AppConfig cfg_;
    mutable std::mutex mutex_;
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
