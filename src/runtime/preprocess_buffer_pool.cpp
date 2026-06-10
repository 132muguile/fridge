#include "fridge/runtime/preprocess_buffer_pool.hpp"

#include <iostream>

namespace fridge {

PreprocessRgaBuffer::~PreprocessRgaBuffer() { unbind(); }

bool PreprocessRgaBuffer::bind(int width, int height, int rk_format) {
    if (width <= 0 || height <= 0) {
        return false;
    }
    if (valid() && width_ == width && height_ == height && format_ == rk_format) {
        return true;
    }
    unbind();

    const size_t bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    storage_.assign(bytes, 0);
    handle_ = importbuffer_virtualaddr(storage_.data(), width, height, rk_format);
    if (handle_ == 0) {
        storage_.clear();
        return false;
    }
    width_ = width;
    height_ = height;
    format_ = rk_format;
    return true;
}

void PreprocessRgaBuffer::unbind() {
    if (handle_ != 0) {
        releasebuffer_handle(handle_);
        handle_ = 0;
    }
    width_ = 0;
    height_ = 0;
    format_ = 0;
}

uint8_t* PreprocessRgaBuffer::data() { return storage_.data(); }

const uint8_t* PreprocessRgaBuffer::data() const { return storage_.data(); }

size_t PreprocessRgaBuffer::byteSize() const { return storage_.size(); }

rga_buffer_t PreprocessRgaBuffer::wrap() const {
    if (!valid()) {
        return {};
    }
    return wrapbuffer_handle(handle_, width_, height_, format_);
}

bool PreprocessLetterboxSlot::init(int w, int h) {
    if (w <= 0 || h <= 0) {
        return false;
    }
    if (ready && width == w && height == h) {
        return true;
    }
    canvas_bgr.unbind();
    rgb_nhwc.unbind();
    ready = false;
    width = w;
    height = h;
    if (!canvas_bgr.bind(w, h, RK_FORMAT_BGR_888)) {
        return false;
    }
    if (!rgb_nhwc.bind(w, h, RK_FORMAT_RGB_888)) {
        canvas_bgr.unbind();
        return false;
    }
    ready = true;
    std::cout << "[PreprocessBufferPool] letterbox " << w << "x" << h
              << " canvas_bgr + rgb_nhwc handles registered\n";
    return true;
}

uint64_t PreprocessBufferPool::slotKey(int width, int height) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(width)) << 32) |
           static_cast<uint32_t>(height);
}

PreprocessLetterboxSlot* PreprocessBufferPool::letterboxSlot(int width, int height) {
    if (width <= 0 || height <= 0) {
        return nullptr;
    }
    const uint64_t key = slotKey(width, height);
    auto it = letterbox_.find(key);
    if (it != letterbox_.end() && it->second.ready) {
        return &it->second;
    }
    auto& slot = letterbox_[key];
    if (!slot.init(width, height)) {
        letterbox_.erase(key);
        std::cerr << "[PreprocessBufferPool] letterbox init failed " << width << "x" << height
                  << "\n";
        return nullptr;
    }
    return &slot;
}

bool PreprocessBufferPool::warmupLetterbox(int width, int height) {
    return letterboxSlot(width, height) != nullptr;
}

RgaSrcImport::~RgaSrcImport() {
    if (handle_ != 0) {
        releasebuffer_handle(handle_);
        handle_ = 0;
    }
}

bool RgaSrcImport::bind(const uint8_t* data, int width, int height, int rk_format) {
    if (handle_ != 0) {
        releasebuffer_handle(handle_);
        handle_ = 0;
    }
    if (!data || width <= 0 || height <= 0) {
        return false;
    }
    handle_ = importbuffer_virtualaddr(const_cast<uint8_t*>(data), width, height, rk_format);
    return handle_ != 0;
}

rga_buffer_t RgaSrcImport::wrap(int width, int height, int rk_format) const {
    if (!valid()) {
        return {};
    }
    return wrapbuffer_handle(handle_, width, height, rk_format);
}

}  // namespace fridge
