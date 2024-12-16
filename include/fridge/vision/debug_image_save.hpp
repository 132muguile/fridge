#pragma once

#include <string>

#include <opencv2/core.hpp>

namespace fridge {

// Save BGR/RGB Mat without libopencv_imgcodecs (no OpenEXR). .jpg/.png -> .ppm path.
bool saveDebugImage(const std::string& path, const cv::Mat& image, bool input_is_rgb);

}  // namespace fridge
