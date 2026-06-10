#include "fridge/runtime/rknn/rknn_engine.hpp"

#include <algorithm>
#include <iostream>
#include <memory>

#include "fridge/runtime/rga_preprocess.hpp"
#include "fridge/runtime/preprocess_executor.hpp"
#include "fridge/vision/debug_image_save.hpp"

namespace fridge {
namespace {

constexpr int kYoloLetterboxGray = 114;

}  // namespace

RknnEngine::RknnEngine(std::string model_path, const AppConfig& cfg, NpuExecutor::Priority npu_priority)
    : model_(std::make_unique<RknnModel>(std::move(model_path))),
      cfg_(cfg),
      npu_priority_(npu_priority) {}

bool RknnEngine::init() {
    NpuExecutor::instance().start();
    if (cfg_.rknn_rga_preprocess) {
        rgaPreprocessAvailable();
    }
    if (!model_->initContext()) {
        return false;
    }
    if (cfg_.rknn_rga_preprocess && rgaPreprocessAvailable()) {
        const InputShape in = model_->inputShape();
        if (in.width > 0 && in.height > 0) {
            PreprocessExecutor::instance().bufferPool().warmupLetterbox(in.width, in.height);
        }
    }
    return true;
}

InputShape RknnEngine::inputShape() const { return model_->inputShape(); }

int RknnEngine::yoloNumClasses() const {
    return model_ ? model_->yoloOutputDesc().num_classes : 0;
}

rknn_context RknnEngine::context() const { return model_ ? model_->context() : 0; }

void RknnEngine::maybeSaveInputDebug(const cv::Mat& nhwc_rgb, int infer_index) {
    const std::string& path = cfg_.rknn_input_debug_path;
    if (path.empty()) {
        return;
    }
    const int every = std::max(1, cfg_.rknn_input_debug_interval);
    if (infer_index % every != 0) {
        return;
    }
    if (saveDebugImage(path, nhwc_rgb, true)) {
        std::cout << "[RknnEngine] saved RKNN input " << nhwc_rgb.cols << "x" << nhwc_rgb.rows
                  << " rgb=" << (cfg_.rknn_input_rgb ? "on" : "off")
                  << " letterbox=" << (cfg_.rknn_letterbox ? "on" : "stretch")
                  << " rga=" << (cfg_.rknn_rga_preprocess ? "on" : "off") << " -> " << path << "\n";
    }
}

bool RknnEngine::preprocess(const cv::Mat& bgr, RknnPreprocessResult& prep,
                            LetterboxMeta& letterbox) {
    if (!model_->ready() || bgr.empty()) {
        return false;
    }

    const InputShape in = model_->inputShape();
    if (in.width <= 0 || in.height <= 0 || in.channels != 3) {
        return false;
    }

    ++infer_index_;
    const bool prefer_rga = cfg_.rknn_rga_preprocess;
    bool ok = false;
    if (cfg_.rknn_letterbox) {
        ok = preprocessLetterboxBgr(bgr, in.width, in.height, cfg_.rknn_input_rgb, kYoloLetterboxGray,
                                    prefer_rga, prep.nhwc, letterbox,
                                    &PreprocessExecutor::instance().bufferPool());
    } else {
        letterbox = {};
        letterbox.source_w = bgr.cols;
        letterbox.source_h = bgr.rows;
        ok = preprocessStretchBgr(bgr, in.width, in.height, cfg_.rknn_input_rgb, prefer_rga,
                                  prep.nhwc);
    }
    if (!ok) {
        return false;
    }

    prep.width = in.width;
    prep.height = in.height;
    prep.channels = in.channels;

    if (!cfg_.rknn_input_debug_path.empty()) {
        cv::Mat dbg(in.height, in.width, CV_8UC3, prep.nhwc.data());
        maybeSaveInputDebug(dbg, infer_index_);
    }
    return true;
}

bool RknnEngine::runNpu(const RknnPreprocessResult& prep, const LetterboxMeta& letterbox,
                         InferOutput& output) {
    if (!model_->ready() || prep.nhwc.empty()) {
        return false;
    }

    const InputShape in = model_->inputShape();
    const YoloV8OutputDesc yolo = model_->yoloOutputDesc();
    if (yolo.num_boxes <= 0 || yolo.num_classes <= 0) {
        return false;
    }

    const OutputTensorDesc out_desc = model_->outputTensorDesc();
    const bool ok = NpuExecutor::instance().run(model_->context(), prep, in, yolo, out_desc,
                                                letterbox, output, npu_priority_);
    if (ok && infer_index_ <= 2 && out_desc.elem_type != TensorElemType::Float32) {
        const char* type_name = "unknown";
        switch (out_desc.elem_type) {
            case TensorElemType::Float16:
                type_name = "fp16";
                break;
            case TensorElemType::Int8:
                type_name = "int8";
                break;
            case TensorElemType::Uint8:
                type_name = "uint8";
                break;
            default:
                break;
        }
        std::cout << "[RknnEngine] raw output path type=" << type_name
                  << " bytes=" << output.raw.size() << " quant=" << (out_desc.is_quant ? 1 : 0)
                  << "\n";
    }
    return ok;
}

std::future<bool> RknnEngine::runNpuAsync(const RknnPreprocessResult& prep,
                                          const LetterboxMeta& letterbox, InferOutput& output,
                                          const std::shared_ptr<InferStageTimings>& timings) {
    std::promise<bool> broken;
    broken.set_value(false);
    if (!model_->ready() || prep.nhwc.empty()) {
        return broken.get_future();
    }

    const InputShape in = model_->inputShape();
    const YoloV8OutputDesc yolo = model_->yoloOutputDesc();
    if (yolo.num_boxes <= 0 || yolo.num_classes <= 0) {
        return broken.get_future();
    }

    const OutputTensorDesc out_desc = model_->outputTensorDesc();
    return NpuExecutor::instance().submitAsync(model_->context(), prep, in, yolo, out_desc,
                                             letterbox, output, npu_priority_, timings);
}

bool RknnEngine::run(const cv::Mat& bgr, InferOutput& output) {
    RknnPreprocessResult prep;
    LetterboxMeta letterbox;
    if (!preprocess(bgr, prep, letterbox)) {
        return false;
    }
    return runNpu(prep, letterbox, output);
}

std::unique_ptr<IInferEngine> createRknnEngine(const std::string& model_path,
                                               const AppConfig& cfg,
                                               NpuExecutor::Priority priority) {
    return std::make_unique<RknnEngine>(model_path, cfg, priority);
}

}  // namespace fridge
