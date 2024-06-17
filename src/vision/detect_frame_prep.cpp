#include "fridge/vision/detect_frame_prep.hpp"

#include <opencv2/imgproc.hpp>

namespace fridge {

cv::Mat resizeBgrMaxWidth(const cv::Mat& frame, int max_width) {
    if (frame.empty() || max_width <= 0 || frame.cols <= max_width) {
        return frame;
    }
    const double scale = static_cast<double>(max_width) / static_cast<double>(frame.cols);
    cv::Mat out;
    cv::resize(frame, out, cv::Size(), scale, scale, cv::INTER_AREA);
    return out;
}

void finalizeDetectPrepGeometry(DetectFramePrep& prep) {
    prep.to_map_x = prep.map_w > 0 && prep.detect_w > 0
                        ? static_cast<float>(prep.map_w) / static_cast<float>(prep.detect_w)
                        : 1.f;
    prep.to_map_y = prep.map_h > 0 && prep.detect_h > 0
                        ? static_cast<float>(prep.map_h) / static_cast<float>(prep.detect_h)
                        : 1.f;
}

void mapRectToFullFrame(Rect2f& box, const DetectFramePrep& prep, int full_w, int full_h) {
    if (prep.detect_w <= 0 || prep.detect_h <= 0 || prep.map_w <= 0 || prep.map_h <= 0) {
        return;
    }
    box.x1 = box.x1 * prep.to_map_x + static_cast<float>(prep.offset_x);
    box.y1 = box.y1 * prep.to_map_y + static_cast<float>(prep.offset_y);
    box.x2 = box.x2 * prep.to_map_x + static_cast<float>(prep.offset_x);
    box.y2 = box.y2 * prep.to_map_y + static_cast<float>(prep.offset_y);
    box.x1 = std::max(0.f, std::min(box.x1, static_cast<float>(full_w - 1)));
    box.y1 = std::max(0.f, std::min(box.y1, static_cast<float>(full_h - 1)));
    box.x2 = std::max(0.f, std::min(box.x2, static_cast<float>(full_w - 1)));
    box.y2 = std::max(0.f, std::min(box.y2, static_cast<float>(full_h - 1)));
}

DetectFramePrep buildDetectFramePrep(const cv::Mat& frame_bgr, const AppConfig& cfg) {
    DetectFramePrep prep;
    if (frame_bgr.empty()) {
        return prep;
    }

    cv::Mat source = frame_bgr;
    int offset_x = 0;
    int offset_y = 0;

    if (cfg.detect_roi_crop) {
        const Rect2f roi = roiRectFromConfig(frame_bgr.cols, frame_bgr.rows, cfg);
        const int x1 = static_cast<int>(roi.x1);
        const int y1 = static_cast<int>(roi.y1);
        const int x2 = static_cast<int>(roi.x2);
        const int y2 = static_cast<int>(roi.y2);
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
    prep.bgr = resizeBgrMaxWidth(source, cfg.detect_max_width);
    prep.detect_w = prep.bgr.cols;
    prep.detect_h = prep.bgr.rows;
    finalizeDetectPrepGeometry(prep);
    return prep;
}

DetectFramePrep buildItemDetectFramePrep(const cv::Mat& frame_bgr, const AppConfig& cfg) {
    AppConfig item_cfg = cfg;
    const int item_max_w =
        cfg.item_detect_max_width > 0 ? cfg.item_detect_max_width : cfg.detect_max_width;
    item_cfg.detect_max_width = item_max_w;
    return buildDetectFramePrep(frame_bgr, item_cfg);
}

void mapDetectionsToFullFrame(std::vector<HandDetection>& dets, const DetectFramePrep& prep,
                              int full_w, int full_h) {
    for (auto& d : dets) {
        mapRectToFullFrame(d.box, prep, full_w, full_h);
    }
}

void mapItemDetectionsToFullFrame(std::vector<ItemDetection>& items, const DetectFramePrep& prep,
                                  int full_w, int full_h) {
    for (auto& it : items) {
        mapRectToFullFrame(it.box, prep, full_w, full_h);
    }
}

}  // namespace fridge
