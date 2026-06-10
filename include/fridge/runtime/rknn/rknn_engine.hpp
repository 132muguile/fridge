#pragma once

#include <future>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/runtime/i_infer_engine.hpp"
#include "fridge/runtime/infer_pipeline_benchmark.hpp"
#include "fridge/runtime/npu_executor.hpp"
#include "fridge/runtime/rknn/rknn_model.hpp"
#include "fridge/runtime/rknn_preprocess.hpp"

namespace fridge {

class RknnEngine : public IInferEngine {
public:
    explicit RknnEngine(std::string model_path, const AppConfig& cfg,
                          NpuExecutor::Priority npu_priority = NpuExecutor::Priority::Hand);

    bool init() override;
    bool run(const cv::Mat& bgr, InferOutput& output) override;
    InputShape inputShape() const override;
    int yoloNumClasses() const override;

    /** CPU letterbox/resize (outside NPU lock). */
    bool preprocess(const cv::Mat& bgr, RknnPreprocessResult& prep, LetterboxMeta& letterbox);
    /** NPU rknn_run via shared executor. */
    bool runNpu(const RknnPreprocessResult& prep, const LetterboxMeta& letterbox,
                InferOutput& output);
    std::future<bool> runNpuAsync(const RknnPreprocessResult& prep, const LetterboxMeta& letterbox,
                                  InferOutput& output,
                                  const std::shared_ptr<InferStageTimings>& timings = nullptr);

    rknn_context context() const;

private:
    void maybeSaveInputDebug(const cv::Mat& nhwc_rgb, int infer_index);

    std::unique_ptr<RknnModel> model_;
    AppConfig cfg_;
    cv::Mat letterbox_buf_;
    NpuExecutor::Priority npu_priority_;
    int infer_index_ = 0;
};

std::unique_ptr<IInferEngine> createRknnEngine(const std::string& model_path,
                                               const AppConfig& cfg,
                                               NpuExecutor::Priority priority =
                                                   NpuExecutor::Priority::Hand);

}  // namespace fridge
