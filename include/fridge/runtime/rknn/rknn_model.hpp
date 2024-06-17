#pragma once

#include <string>
#include <vector>

#include "fridge/runtime/tensor_desc.hpp"
#include "rknn_api.h"

namespace fridge {

class RknnModel {
public:
    explicit RknnModel(std::string path);
    ~RknnModel();

    RknnModel(const RknnModel&) = delete;
    RknnModel& operator=(const RknnModel&) = delete;

    bool load();
    bool initContext();
    bool ready() const { return ready_; }

    rknn_context context() const { return ctx_; }
    InputShape inputShape() const;
    YoloV8OutputDesc yoloOutputDesc() const;
    OutputTensorDesc outputTensorDesc() const;
    size_t outputElementCount() const;

private:
    bool queryTensors();

    std::string path_;
    std::vector<unsigned char> blob_;
    rknn_context ctx_ = 0;
    rknn_input_output_num io_num_{};
    std::vector<rknn_tensor_attr> inputs_;
    std::vector<rknn_tensor_attr> outputs_;
    bool ready_ = false;
};

}  // namespace fridge
