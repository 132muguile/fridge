#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace fridge {

bool encodeJpegBgr(const cv::Mat& bgr, std::vector<uchar>& out, int quality = 80);

}  // namespace fridge
