#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include <im2d.h>

namespace fridge {

/**
 * Fixed-size image buffer with one-time RGA virtualaddr import.
 * Reused across frames to avoid per-frame import/release and alloc/free.
 */
class PreprocessRgaBuffer {
public:
    PreprocessRgaBuffer() = default;
    ~PreprocessRgaBuffer();

    PreprocessRgaBuffer(const PreprocessRgaBuffer&) = delete;
    PreprocessRgaBuffer& operator=(const PreprocessRgaBuffer&) = delete;

    bool bind(int width, int height, int rk_format);
    void unbind();

    uint8_t* data();
    const uint8_t* data() const;
    size_t byteSize() const;
    int width() const { return width_; }
    int height() const { return height_; }
    rga_buffer_handle_t handle() const { return handle_; }
    rga_buffer_t wrap() const;
    bool valid() const { return handle_ != 0; }

private:
    std::vector<uint8_t> storage_;
    rga_buffer_handle_t handle_ = 0;
    int width_ = 0;
    int height_ = 0;
    int format_ = 0;
};

/** Letterbox scratch for one RKNN input size (e.g. 416x416x3). */
struct PreprocessLetterboxSlot {
    int width = 0;
    int height = 0;
    PreprocessRgaBuffer canvas_bgr;
    PreprocessRgaBuffer rgb_nhwc;
    bool ready = false;

    bool init(int w, int h);
};

/**
 * Worker-owned fixed-size buffer pool for RKNN letterbox preprocess.
 * Not a thread pool — only PreprocessExecutor worker thread should use this.
 */
class PreprocessBufferPool {
public:
    PreprocessLetterboxSlot* letterboxSlot(int width, int height);
    bool warmupLetterbox(int width, int height);

private:
    static uint64_t slotKey(int width, int height);

    std::unordered_map<uint64_t, PreprocessLetterboxSlot> letterbox_;
};

/** RAII per-frame source import (camera Mat address changes every frame). */
class RgaSrcImport {
public:
    RgaSrcImport() = default;
    ~RgaSrcImport();

    RgaSrcImport(const RgaSrcImport&) = delete;
    RgaSrcImport& operator=(const RgaSrcImport&) = delete;

    bool bind(const uint8_t* data, int width, int height, int rk_format);
    rga_buffer_t wrap(int width, int height, int rk_format) const;
    bool valid() const { return handle_ != 0; }

private:
    rga_buffer_handle_t handle_ = 0;
};

}  // namespace fridge
