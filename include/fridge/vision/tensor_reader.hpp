#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "fridge/runtime/infer_output.hpp"

namespace fridge {

inline float fp16ToFloat(uint16_t bits) {
    const uint32_t sign = (bits >> 15) & 0x1u;
    const uint32_t exp = (bits >> 10) & 0x1fu;
    const uint32_t mant = bits & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) {
            return sign ? -0.f : 0.f;
        }
        const float m = static_cast<float>(mant) / 1024.f;
        const float v = m * std::ldexp(1.f, -14);
        return sign ? -v : v;
    }
    if (exp == 31) {
        if (mant != 0) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        return sign ? -std::numeric_limits<float>::infinity()
                    : std::numeric_limits<float>::infinity();
    }
    const float m = 1.f + static_cast<float>(mant) / 1024.f;
    const float v = m * std::ldexp(1.f, static_cast<int>(exp) - 15);
    return sign ? -v : v;
}

inline float sigmoid(float x) {
    x = std::max(-50.f, std::min(50.f, x));
    return 1.f / (1.f + std::exp(-x));
}

inline float toProbability(float raw) {
    if (raw >= 0.f && raw <= 1.f) {
        return raw;
    }
    return sigmoid(raw);
}

inline float logitThreshold(float conf_thresh) {
    const float conf = std::max(1e-6f, std::min(1.f - 1e-6f, conf_thresh));
    return std::log(conf / (1.f - conf));
}

inline bool rawPassesScoreThreshold(float raw, float conf_thresh) {
    if (raw >= 0.f && raw <= 1.f) {
        return raw >= conf_thresh;
    }
    return raw >= logitThreshold(conf_thresh);
}

class InferTensorReader {
public:
    explicit InferTensorReader(const InferOutput& output) : output_(output) {}

    bool empty() const {
        return elemCount() == 0 || output_.yolo.num_boxes <= 0 || output_.yolo.num_classes <= 0;
    }

    size_t elemCount() const {
        if (!output_.tensor.empty()) {
            return output_.tensor.size();
        }
        const auto& desc = output_.output_desc;
        if (desc.elem_count > 0) {
            return desc.elem_count;
        }
        if (desc.elem_type == TensorElemType::Float16) {
            return output_.raw.size() / sizeof(uint16_t);
        }
        if (desc.elem_type == TensorElemType::Float32) {
            return output_.raw.size() / sizeof(float);
        }
        return output_.raw.size();
    }

    float at(int ch, int box, bool box_major) const {
        const int num_boxes = output_.yolo.num_boxes;
        const int num_classes = output_.yolo.num_classes;
        const int stride = 4 + num_classes;
        size_t index = 0;
        if (box_major) {
            index = static_cast<size_t>(box) * static_cast<size_t>(stride) +
                    static_cast<size_t>(ch);
        } else {
            index = static_cast<size_t>(ch) * static_cast<size_t>(num_boxes) +
                    static_cast<size_t>(box);
        }
        return readIndex(index);
    }

    float minValue() const {
        const size_t n = elemCount();
        if (n == 0) {
            return 0.f;
        }
        float v = readIndex(0);
        for (size_t i = 1; i < n; ++i) {
            v = std::min(v, readIndex(i));
        }
        return v;
    }

    float maxValue() const {
        const size_t n = elemCount();
        if (n == 0) {
            return 0.f;
        }
        float v = readIndex(0);
        for (size_t i = 1; i < n; ++i) {
            v = std::max(v, readIndex(i));
        }
        return v;
    }

    float linearAt(size_t index) const { return readIndex(index); }

private:
    const InferOutput& output_;

    float readIndex(size_t index) const {
        if (!output_.tensor.empty()) {
            return index < output_.tensor.size() ? output_.tensor[index] : 0.f;
        }
        const auto& desc = output_.output_desc;
        switch (desc.elem_type) {
            case TensorElemType::Float16: {
                const size_t byte_off = index * sizeof(uint16_t);
                if (byte_off + sizeof(uint16_t) > output_.raw.size()) {
                    return 0.f;
                }
                uint16_t bits = 0;
                std::memcpy(&bits, output_.raw.data() + byte_off, sizeof(uint16_t));
                return fp16ToFloat(bits);
            }
            case TensorElemType::Int8: {
                if (index >= output_.raw.size()) {
                    return 0.f;
                }
                const int8_t q = static_cast<int8_t>(output_.raw[index]);
                return (static_cast<float>(q) - static_cast<float>(desc.zp)) * desc.scale;
            }
            case TensorElemType::Uint8: {
                if (index >= output_.raw.size()) {
                    return 0.f;
                }
                const uint8_t q = output_.raw[index];
                return (static_cast<float>(q) - static_cast<float>(desc.zp)) * desc.scale;
            }
            case TensorElemType::Float32: {
                const size_t byte_off = index * sizeof(float);
                if (byte_off + sizeof(float) > output_.raw.size()) {
                    return 0.f;
                }
                float v = 0.f;
                std::memcpy(&v, output_.raw.data() + byte_off, sizeof(float));
                return v;
            }
        }
        return 0.f;
    }
};

}  // namespace fridge
