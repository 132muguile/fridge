#include "fridge/vision/detect_frame_prep.hpp"

#include "fridge/runtime/rga_preprocess.hpp"

#include <chrono>
#include <cmath>
#include <fstream>

#include <opencv2/imgproc.hpp>

namespace fridge {

cv::Mat cropResizeBgrMaxWidth(const cv::Mat& full, int x, int y, int w, int h, int max_width,
                              bool prefer_rga) {
    if (full.empty() || w <= 0 || h <= 0) {
        return {};
    }
    const int x1 = std::max(0, x);
    const int y1 = std::max(0, y);
    const int x2 = std::min(full.cols, x + w);
    const int y2 = std::min(full.rows, y + h);
    const int crop_w = x2 - x1;
    const int crop_h = y2 - y1;
    if (crop_w <= 0 || crop_h <= 0) {
        return {};
    }

    int dst_w = crop_w;
    int dst_h = crop_h;
    if (max_width > 0 && crop_w > max_width) {
        dst_w = max_width;
        dst_h = std::max(
            1, static_cast<int>(std::round(static_cast<double>(crop_h) * max_width /
                                            static_cast<double>(crop_w))));
    }

    cv::Mat out;
    if (cropResizeBgrMat(full, out, x1, y1, crop_w, crop_h, dst_w, dst_h, prefer_rga)) {
        return out;
    }
    const cv::Mat cropped = full(cv::Rect(x1, y1, crop_w, crop_h));
    return resizeBgrMaxWidth(cropped, max_width, prefer_rga);
}

cv::Mat resizeBgrMaxWidth(const cv::Mat& frame, int max_width, bool prefer_rga) {
    if (frame.empty() || max_width <= 0 || frame.cols <= max_width) {
        return frame;
    }
    const int dst_w = max_width;
    const int dst_h =
        std::max(1, static_cast<int>(std::round(static_cast<double>(frame.rows) * max_width /
                                                 static_cast<double>(frame.cols))));
    cv::Mat out;
    if (!resizeBgrMat(frame, out, dst_w, dst_h, prefer_rga)) {
        const double scale = static_cast<double>(max_width) / static_cast<double>(frame.cols);
        cv::resize(frame, out, cv::Size(), scale, scale, cv::INTER_AREA);
    }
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

    int offset_x = 0;
    int offset_y = 0;
    int map_w = frame_bgr.cols;
    int map_h = frame_bgr.rows;

    if (cfg.detect_roi_crop) {
        const Rect2f roi = handDetectRoiRectFromConfig(frame_bgr.cols, frame_bgr.rows, cfg);
        const int x1 = static_cast<int>(roi.x1);
        const int y1 = static_cast<int>(roi.y1);
        const int x2 = static_cast<int>(roi.x2);
        const int y2 = static_cast<int>(roi.y2);
        if (x2 > x1 + 32 && y2 > y1 + 32) {
            offset_x = x1;
            offset_y = y1;
            map_w = x2 - x1;
            map_h = y2 - y1;
            prep.bgr = cropResizeBgrMaxWidth(frame_bgr, x1, y1, map_w, map_h,
                                             cfg.detect_max_width, cfg.rknn_rga_preprocess);
            prep.map_w = map_w;
            prep.map_h = map_h;
            prep.offset_x = offset_x;
            prep.offset_y = offset_y;
            prep.detect_w = prep.bgr.cols;
            prep.detect_h = prep.bgr.rows;
            finalizeDetectPrepGeometry(prep);
            return prep;
        }
    }

    prep.map_w = map_w;
    prep.map_h = map_h;
    prep.offset_x = offset_x;
    prep.offset_y = offset_y;
    prep.bgr = resizeBgrMaxWidth(frame_bgr, cfg.detect_max_width, cfg.rknn_rga_preprocess);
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
    DetectFramePrep prep = buildDetectFramePrep(frame_bgr, item_cfg);
    // #region agent log
    {
        std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
        _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"A,E\",\"location\":\"detect_frame_prep.cpp:buildItemDetectFramePrep\","
            << "\"message\":\"item prep via detect_roi\",\"data\":{\"offset_x\":" << prep.offset_x
            << ",\"offset_y\":" << prep.offset_y << ",\"map_w\":" << prep.map_w
            << ",\"map_h\":" << prep.map_h << ",\"detect_w\":" << prep.detect_w
            << ",\"detect_h\":" << prep.detect_h << ",\"to_map_x\":" << prep.to_map_x
            << ",\"to_map_y\":" << prep.to_map_y << ",\"bgr_empty\":" << (prep.bgr.empty() ? 1 : 0)
            << "},\"timestamp\":"
            << std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
                   .count()
            << "}\n";
    }
    // #endregion
    return prep;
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
