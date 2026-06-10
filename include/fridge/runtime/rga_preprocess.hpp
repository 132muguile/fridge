#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "fridge/runtime/infer_output.hpp"

namespace fridge {

class PreprocessBufferPool;

/** True after a successful probe (or prior successful preprocess). */
bool rgaPreprocessAvailable();

/**
 * Letterbox BGR source into model-sized NHWC buffer (RGB or BGR per output_rgb).
 * Falls back to OpenCV when RGA is unavailable or fails.
 */
bool preprocessLetterboxBgr(const cv::Mat& bgr,
                            int dst_w,
                            int dst_h,
                            bool output_rgb,
                            int pad_gray,
                            bool prefer_rga,
                            std::vector<uint8_t>& out_nhwc,
                            LetterboxMeta& letterbox,
                            PreprocessBufferPool* buffer_pool = nullptr);

/** Stretch BGR to model size (no letterbox padding). */
bool preprocessStretchBgr(const cv::Mat& bgr,
                          int dst_w,
                          int dst_h,
                          bool output_rgb,
                          bool prefer_rga,
                          std::vector<uint8_t>& out_nhwc);

/** Resize BGR Mat to dst_w x dst_h; uses RGA when prefer_rga and available. */
bool resizeBgrMat(const cv::Mat& src, cv::Mat& dst, int dst_w, int dst_h, bool prefer_rga);

/** Crop a BGR sub-rectangle; uses RGA imcrop when prefer_rga and available. */
bool cropBgrMat(const cv::Mat& src, cv::Mat& dst, int x, int y, int w, int h, bool prefer_rga);

/**
 * Crop source region and resize to dst_w x dst_h in one RGA improcess pass.
 * Falls back to crop + resize when RGA is unavailable or fails.
 */
bool cropResizeBgrMat(const cv::Mat& src, cv::Mat& dst, int x, int y, int crop_w, int crop_h,
                      int dst_w, int dst_h, bool prefer_rga);

/** BGR to RGB in-place buffer (w*h*3 bytes). */
bool convertBgrToRgbBuffer(std::vector<uint8_t>& bgr_nhwc, int w, int h, bool prefer_rga);

}  // namespace fridge
