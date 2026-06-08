#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/runtime/i_infer_engine.hpp"
#include "fridge/runtime/rknn/rknn_model.hpp"

namespace fridge {

class RknnEngine : public IInferEngine {
public:
    explicit RknnEngine(std::string model_path, const AppConfig& cfg);

    bool init() override;
    bool run(const cv::Mat& bgr, InferOutput& output) override;
    InputShape inputShape() const override;
    int yoloNumClasses() const override;

private:
    void maybeSaveInputDebug(const cv::Mat& nhwc_rgb, int infer_index);

    std::unique_ptr<RknnModel> model_;
    AppConfig cfg_;
    cv::Mat letterbox_buf_;
    int infer_index_ = 0;
};

std::unique_ptr<IInferEngine> createRknnEngine(const std::string& model_path,
                                               const AppConfig& cfg);

}  // namespace fridge
