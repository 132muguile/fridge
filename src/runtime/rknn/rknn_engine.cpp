#include "fridge/runtime/rknn/rknn_engine.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <mutex>

#include "fridge/vision/debug_image_save.hpp"

#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

constexpr int kYoloLetterboxGray = 114;

std::mutex& rknnDeviceMutex() {
    static std::mutex m;
    return m;
}

}  // namespace

RknnEngine::RknnEngine(std::string model_path, const AppConfig& cfg)
    : model_(std::make_unique<RknnModel>(std::move(model_path))), cfg_(cfg) {}

bool RknnEngine::init() { return model_->initContext(); }

InputShape RknnEngine::inputShape() const { return model_->inputShape(); }

int RknnEngine::yoloNumClasses() const {
    return model_ ? model_->yoloOutputDesc().num_classes : 0;
}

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
                  << " letterbox=" << (cfg_.rknn_letterbox ? "on" : "stretch") << " -> " << path
                  << "\n";
    }
}

bool RknnEngine::run(const cv::Mat& bgr, InferOutput& output) {
    if (!model_->ready() || bgr.empty()) {
        return false;
    }

    const InputShape in = model_->inputShape();
    const YoloV8OutputDesc yolo = model_->yoloOutputDesc();
    if (in.width <= 0 || in.height <= 0 || in.channels != 3 || yolo.num_boxes <= 0 ||
        yolo.num_classes <= 0) {
        return false;
    }

    cv::Mat rgb;
    output.letterbox = {};
    output.letterbox.source_w = bgr.cols;
    output.letterbox.source_h = bgr.rows;

    if (cfg_.rknn_letterbox) {
        const float r = std::min(static_cast<float>(in.width) / static_cast<float>(bgr.cols),
                                 static_cast<float>(in.height) / static_cast<float>(bgr.rows));
        const int new_w = std::max(1, static_cast<int>(std::round(bgr.cols * r)));
        const int new_h = std::max(1, static_cast<int>(std::round(bgr.rows * r)));
        const int pad_x = (in.width - new_w) / 2;
        const int pad_y = (in.height - new_h) / 2;

        letterbox_buf_.create(in.height, in.width, CV_8UC3);
        letterbox_buf_.setTo(cv::Scalar(kYoloLetterboxGray, kYoloLetterboxGray, kYoloLetterboxGray));
        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(new_w, new_h));
        resized.copyTo(letterbox_buf_(cv::Rect(pad_x, pad_y, new_w, new_h)));

        output.letterbox.enabled = true;
        output.letterbox.scale = r;
        output.letterbox.pad_x = pad_x;
        output.letterbox.pad_y = pad_y;

        if (cfg_.rknn_input_rgb) {
            cv::cvtColor(letterbox_buf_, rgb, cv::COLOR_BGR2RGB);
        } else {
            rgb = letterbox_buf_;
        }
    } else {
        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(in.width, in.height));
        if (cfg_.rknn_input_rgb) {
            cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        } else {
            rgb = resized;
        }
    }

    if (!rgb.isContinuous()) {
        rgb = rgb.clone();
    }

    ++infer_index_;
    maybeSaveInputDebug(rgb, infer_index_);

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.size = static_cast<uint32_t>(in.width * in.height * in.channels);
    input.buf = rgb.data;
    input.pass_through = 0;

    rknn_context ctx = model_->context();
    {
        std::lock_guard<std::mutex> lock(rknnDeviceMutex());
        if (rknn_inputs_set(ctx, 1, &input) < 0) {
            return false;
        }
        if (rknn_run(ctx, nullptr) < 0) {
            return false;
        }

        rknn_output out_tensor{};
        out_tensor.want_float = 1;
        out_tensor.is_prealloc = 0;
        if (rknn_outputs_get(ctx, 1, &out_tensor, nullptr) < 0) {
            return false;
        }
        if (!out_tensor.buf) {
            rknn_outputs_release(ctx, 1, &out_tensor);
            return false;
        }

        const size_t elem_count =
            static_cast<size_t>(yolo.num_classes + 4) * static_cast<size_t>(yolo.num_boxes);
        const size_t out_cap = model_->outputElementCount();
        if (elem_count == 0 || out_cap == 0 || elem_count > out_cap) {
            std::cerr << "[RknnEngine] output size mismatch want=" << elem_count
                      << " cap=" << out_cap << "\n";
            rknn_outputs_release(ctx, 1, &out_tensor);
            return false;
        }
        output.tensor.assign(static_cast<float*>(out_tensor.buf),
                             static_cast<float*>(out_tensor.buf) + elem_count);
        rknn_outputs_release(ctx, 1, &out_tensor);
    }
    output.input = in;
    output.yolo = yolo;
    return true;
}

std::unique_ptr<IInferEngine> createRknnEngine(const std::string& model_path,
                                               const AppConfig& cfg) {
    return std::make_unique<RknnEngine>(model_path, cfg);
}

}  // namespace fridge
