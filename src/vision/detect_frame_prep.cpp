#include "fridge/vision/detect_frame_prep.hpp"

#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

cv::Mat resizeMaxWidth(const cv::Mat& frame, int max_width) {
    if (frame.empty() || max_width <= 0 || frame.cols <= max_width) {
        return frame;
    }
    const double scale = static_cast<double>(max_width) / static_cast<double>(frame.cols);
    cv::Mat out;
    cv::resize(frame, out, cv::Size(), scale, scale, cv::INTER_AREA);
    return out;
}

}  // namespace

DetectFramePrep buildDetectFramePrep(const cv::Mat& frame_bgr, const AppConfig& cfg) {
    DetectFramePrep prep;
    if (frame_bgr.empty()) {
        return prep;
    }

    cv::Mat source = frame_bgr;
    int offset_x = 0;
    int offset_y = 0;

    if (cfg.detect_roi_crop) {
        const int w = frame_bgr.cols;
        const int h = frame_bgr.rows;
        const float m = cfg.detect_roi_margin;
        const int x1 = std::max(0, static_cast<int>((cfg.roi_inner_x_min - m) * w));
        const int y1 = std::max(0, static_cast<int>((cfg.roi_inner_y_min - m) * h));
        const int x2 = std::min(w, static_cast<int>((cfg.roi_inner_x_max + m) * w));
        const int y2 = std::min(h, static_cast<int>((cfg.roi_inner_y_max + m) * h));
        if (x2 > x1 + 32 && y2 > y1 + 32) {
            source = frame_bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1));
            offset_x = x1;
            offset_y = y1;
        }
    }

    prep.map_w = source.cols;
    prep.map_h = source.rows;
    prep.offset_x = offset_x;
    prep.offset_y = offset_y;
    prep.bgr = resizeMaxWidth(source, cfg.detect_max_width);
    prep.detect_w = prep.bgr.cols;
    prep.detect_h = prep.bgr.rows;
    prep.to_map_x = prep.map_w > 0 && prep.detect_w > 0
                        ? static_cast<float>(prep.map_w) / static_cast<float>(prep.detect_w)
                        : 1.f;
    prep.to_map_y = prep.map_h > 0 && prep.detect_h > 0
                        ? static_cast<float>(prep.map_h) / static_cast<float>(prep.detect_h)
                        : 1.f;
    return prep;
}

DetectFramePrep buildItemDetectFramePrep(const cv::Mat& frame_bgr, const AppConfig& cfg) {
    AppConfig item_cfg = cfg;
    const int item_max_w = cfg.item_detect_max_width > 0 ? cfg.item_detect_max_width : cfg.detect_max_width;
    item_cfg.detect_max_width = item_max_w;
    return buildDetectFramePrep(frame_bgr, item_cfg);
}

void mapDetectionsToFullFrame(std::vector<HandDetection>& dets, const DetectFramePrep& prep,
                              int full_w, int full_h) {
    if (prep.detect_w <= 0 || prep.detect_h <= 0 || prep.map_w <= 0 || prep.map_h <= 0) {
        return;
    }
    for (auto& d : dets) {
        d.box.x1 = d.box.x1 * prep.to_map_x + static_cast<float>(prep.offset_x);
        d.box.y1 = d.box.y1 * prep.to_map_y + static_cast<float>(prep.offset_y);
        d.box.x2 = d.box.x2 * prep.to_map_x + static_cast<float>(prep.offset_x);
        d.box.y2 = d.box.y2 * prep.to_map_y + static_cast<float>(prep.offset_y);
        d.box.x1 = std::max(0.f, std::min(d.box.x1, static_cast<float>(full_w - 1)));
        d.box.y1 = std::max(0.f, std::min(d.box.y1, static_cast<float>(full_h - 1)));
        d.box.x2 = std::max(0.f, std::min(d.box.x2, static_cast<float>(full_w - 1)));
        d.box.y2 = std::max(0.f, std::min(d.box.y2, static_cast<float>(full_h - 1)));
    }
}

void mapItemDetectionsToFullFrame(std::vector<ItemDetection>& items, const DetectFramePrep& prep,
                                  int full_w, int full_h) {
    if (prep.detect_w <= 0 || prep.detect_h <= 0 || prep.map_w <= 0 || prep.map_h <= 0) {
        return;
    }
    for (auto& it : items) {
        it.box.x1 = it.box.x1 * prep.to_map_x + static_cast<float>(prep.offset_x);
        it.box.y1 = it.box.y1 * prep.to_map_y + static_cast<float>(prep.offset_y);
        it.box.x2 = it.box.x2 * prep.to_map_x + static_cast<float>(prep.offset_x);
        it.box.y2 = it.box.y2 * prep.to_map_y + static_cast<float>(prep.offset_y);
        it.box.x1 = std::max(0.f, std::min(it.box.x1, static_cast<float>(full_w - 1)));
        it.box.y1 = std::max(0.f, std::min(it.box.y1, static_cast<float>(full_h - 1)));
        it.box.x2 = std::max(0.f, std::min(it.box.x2, static_cast<float>(full_w - 1)));
        it.box.y2 = std::max(0.f, std::min(it.box.y2, static_cast<float>(full_h - 1)));
    }
}

}  // namespace fridge
