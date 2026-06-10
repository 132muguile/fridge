#pragma once

#include <string>

#include <opencv2/core.hpp>

namespace fridge {

// Save BGR/RGB Mat without libopencv_imgcodecs (no OpenEXR). .jpg/.png -> .ppm path.
bool saveDebugImage(const std::string& path, const cv::Mat& image, bool input_is_rgb);

/** Load P6 RGB PPM written by saveDebugImage; returns BGR cv::Mat. */
bool loadDebugImagePpm(const std::string& path, cv::Mat& bgr_out);

}  // namespace fridge
