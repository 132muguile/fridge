#include "fridge/runtime/rknn/rknn_model.hpp"

#include <fstream>
#include <iostream>
#include <limits>

#include "fridge/core/thread_utils.hpp"

namespace fridge {
namespace {

bool parseInputShape(const rknn_tensor_attr& attr, InputShape& shape) {
    if (attr.n_dims < 3) {
        return false;
    }
    if (attr.fmt == RKNN_TENSOR_NHWC) {
        if (attr.n_dims == 4) {
            shape.height = static_cast<int>(attr.dims[1]);
            shape.width = static_cast<int>(attr.dims[2]);
            shape.channels = static_cast<int>(attr.dims[3]);
            return true;
        }
        if (attr.n_dims == 3) {
            shape.height = static_cast<int>(attr.dims[0]);
            shape.width = static_cast<int>(attr.dims[1]);
            shape.channels = static_cast<int>(attr.dims[2]);
            return true;
        }
    } else if (attr.fmt == RKNN_TENSOR_NCHW && attr.n_dims == 4) {
        shape.channels = static_cast<int>(attr.dims[1]);
        shape.height = static_cast<int>(attr.dims[2]);
        shape.width = static_cast<int>(attr.dims[3]);
        return true;
    }
    return false;
}

}  // namespace

RknnModel::RknnModel(std::string path) : path_(std::move(path)) {}

RknnModel::~RknnModel() {
    if (ctx_) {
        rknn_destroy(ctx_);
        ctx_ = 0;
    }
}

bool RknnModel::load() {
    std::ifstream file(path_, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "[RknnModel] open failed: " << path_ << std::endl;
        return false;
    }
    const auto size = file.tellg();
    if (size <= 0) {
        return false;
    }
    file.seekg(0, std::ios::beg);
    blob_.resize(static_cast<size_t>(size));
    return static_cast<bool>(file.read(reinterpret_cast<char*>(blob_.data()), size));
}

bool RknnModel::initContext() {
    if (!load()) {
        return false;
    }

    normalizeCurrentThreadScheduling();
    int ret = rknn_init(&ctx_, blob_.data(), static_cast<uint32_t>(blob_.size()), 0, nullptr);
    if (ret < 0) {
        std::cerr << "[RknnModel] rknn_init failed ret=" << ret << std::endl;
        return false;
    }

    if (!queryTensors()) {
        rknn_destroy(ctx_);
        ctx_ = 0;
        return false;
    }

    const InputShape in = inputShape();
    const YoloV8OutputDesc yolo = yoloOutputDesc();
    std::cout << "[RknnModel] " << path_ << " input=" << in.width << "x" << in.height
              << " classes=" << yolo.num_classes << " boxes=" << yolo.num_boxes
              << " (layout from rknn_output_layout config, not tensor dims)" << std::endl;
    if (yolo.num_boxes <= 0 || yolo.num_classes <= 0) {
        std::cerr << "[RknnModel] unsupported output tensor shape\n";
        rknn_destroy(ctx_);
        ctx_ = 0;
        return false;
    }

    ready_ = true;
    return true;
}

bool RknnModel::queryTensors() {
    int ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    if (ret < 0 || io_num_.n_input < 1 || io_num_.n_output < 1) {
        std::cerr << "[RknnModel] rknn_query IN_OUT_NUM failed ret=" << ret
                  << " n_input=" << io_num_.n_input << " n_output=" << io_num_.n_output
                  << std::endl;
        return false;
    }

    inputs_.resize(io_num_.n_input);
    outputs_.resize(io_num_.n_output);

    for (uint32_t i = 0; i < io_num_.n_input; ++i) {
        inputs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &inputs_[i], sizeof(rknn_tensor_attr));
        if (ret < 0) {
            std::cerr << "[RknnModel] rknn_query INPUT_ATTR index=" << i << " ret=" << ret
                      << std::endl;
            return false;
        }
    }
    std::cout << "[RknnModel] n_input=" << io_num_.n_input << " n_output=" << io_num_.n_output
              << std::endl;
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
        outputs_[i].index = i;
        ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &outputs_[i], sizeof(rknn_tensor_attr));
        if (ret < 0) {
            std::cerr << "[RknnModel] rknn_query OUTPUT_ATTR index=" << i << " ret=" << ret
                      << std::endl;
            return false;
        }
        const auto& o = outputs_[i];
        std::cout << "[RknnModel] output[" << i << "] name=" << o.name << " n_dims=" << o.n_dims
                  << " dims=[";
        for (uint32_t d = 0; d < o.n_dims; ++d) {
            std::cout << o.dims[d] << (d + 1 < o.n_dims ? "," : "");
        }
        std::cout << "] n_elems=" << o.n_elems << " type=" << o.type << " qnt=" << o.qnt_type
                  << " scale=" << o.scale << " zp=" << o.zp << " fmt=" << o.fmt << std::endl;
    }

    return true;
}

InputShape RknnModel::inputShape() const {
    InputShape shape;
    if (!inputs_.empty()) {
        parseInputShape(inputs_[0], shape);
    }
    return shape;
}

YoloV8OutputDesc RknnModel::yoloOutputDesc() const {
    YoloV8OutputDesc desc;
    if (outputs_.size() != 1) {
        return desc;
    }
    const auto& out = outputs_[0];
    // YOLOv8: [1, 4+nc, num_boxes]  e.g. [1,5,3549]@416 or [1,84,8400]@640
    if (out.n_dims == 3 && out.dims[0] == 1) {
        const int d1 = static_cast<int>(out.dims[1]);
        const int d2 = static_cast<int>(out.dims[2]);
        if (d1 >= 5 && d1 < d2) {
            // dims [1,5,3549]: 只解析 C/N；内存布局由 rknn_output_layout 配置，不按 dims 猜
            desc.num_classes = d1 - 4;
            desc.num_boxes = d2;
        } else if (d2 >= 5 && d2 < d1) {
            desc.num_boxes = d1;
            desc.num_classes = d2 - 4;
        }
    }
    return desc;
}

OutputTensorDesc RknnModel::outputTensorDesc() const {
    OutputTensorDesc desc;
    if (outputs_.empty()) {
        return desc;
    }
    const auto& out = outputs_[0];
    desc.elem_count = outputElementCount();
    desc.byte_size = static_cast<size_t>(out.size);
    desc.scale = out.scale;
    desc.zp = out.zp;
    switch (out.type) {
        case RKNN_TENSOR_FLOAT16:
            desc.elem_type = TensorElemType::Float16;
            break;
        case RKNN_TENSOR_INT8:
            desc.elem_type = TensorElemType::Int8;
            desc.is_quant = true;
            break;
        case RKNN_TENSOR_UINT8:
            desc.elem_type = TensorElemType::Uint8;
            desc.is_quant = true;
            break;
        case RKNN_TENSOR_FLOAT32:
        default:
            desc.elem_type = TensorElemType::Float32;
            break;
    }
    if (out.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC ||
        out.qnt_type == RKNN_TENSOR_QNT_DFP) {
        desc.is_quant = true;
    }
    return desc;
}

size_t RknnModel::outputElementCount() const {
    if (outputs_.empty()) {
        return 0;
    }
    const auto& out = outputs_[0];
    if (out.n_dims <= 0) {
        return 0;
    }
    size_t count = 1;
    for (uint32_t i = 0; i < static_cast<uint32_t>(out.n_dims); ++i) {
        const size_t dim = static_cast<size_t>(out.dims[i]);
        if (dim == 0) {
            return 0;
        }
        if (count > (std::numeric_limits<size_t>::max() / dim)) {
            return 0;
        }
        count *= dim;
    }
    return count;
}

}  // namespace fridge
