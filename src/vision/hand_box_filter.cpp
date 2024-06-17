#include "fridge/vision/hand_box_filter.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

float clamp01(float v) { return std::max(0.f, std::min(1.f, v)); }

}  // namespace

void updateRoiMotionMask(const cv::Mat& frame_bgr, const AppConfig& cfg, RoiMotionState& state) {
    if (frame_bgr.empty()) {
        return;
    }
    const int w = frame_bgr.cols;
    const int h = frame_bgr.rows;
    const int x1 = std::max(0, static_cast<int>(cfg.detect_roi_x_min * w));
    const int y1 = std::max(
        0, static_cast<int>((cfg.detect_roi_y_min - cfg.motion_roi_y_expand) * h));
    const int x2 = std::min(w, static_cast<int>(cfg.detect_roi_x_max * w));
    const int y2 = std::min(h, static_cast<int>(cfg.detect_roi_y_max * h));
    if (x2 <= x1 + 8 || y2 <= y1 + 8) {
        state.motion_mask.release();
        return;
    }

    state.roi_x = x1;
    state.roi_y = y1;

    cv::Mat gray;
    cv::cvtColor(frame_bgr, gray, cv::COLOR_BGR2GRAY);
    const cv::Mat roi = gray(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    if (state.prev_roi_gray.empty() || state.prev_roi_gray.size() != roi.size()) {
        state.prev_roi_gray = roi.clone();
        state.motion_mask = cv::Mat::zeros(roi.size(), CV_8UC1);
        return;
    }

    cv::Mat diff;
    cv::absdiff(roi, state.prev_roi_gray, diff);
    state.prev_roi_gray = roi.clone();
    cv::threshold(diff, state.motion_mask, cfg.roi_motion_threshold, 255, cv::THRESH_BINARY);
}

float boxMotionOverlap(const Rect2f& box, int frame_w, int frame_h, const RoiMotionState& state) {
    if (state.motion_mask.empty() || frame_w <= 0 || frame_h <= 0) {
        return 0.f;
    }

    const int bx1 = std::max(0, static_cast<int>(std::floor(box.x1)));
    const int by1 = std::max(0, static_cast<int>(std::floor(box.y1)));
    const int bx2 = std::min(frame_w, static_cast<int>(std::ceil(box.x2)));
    const int by2 = std::min(frame_h, static_cast<int>(std::ceil(box.y2)));
    if (bx2 <= bx1 + 2 || by2 <= by1 + 2) {
        return 0.f;
    }

    const int rx1 = std::max(bx1, state.roi_x);
    const int ry1 = std::max(by1, state.roi_y);
    const int rx2 = std::min(bx2, state.roi_x + state.motion_mask.cols);
    const int ry2 = std::min(by2, state.roi_y + state.motion_mask.rows);
    if (rx2 <= rx1 || ry2 <= ry1) {
        return 0.f;
    }

    const cv::Rect roi_rect(rx1 - state.roi_x, ry1 - state.roi_y, rx2 - rx1, ry2 - ry1);
    const int motion_px = cv::countNonZero(state.motion_mask(roi_rect));
    const float box_area = static_cast<float>((bx2 - bx1) * (by2 - by1));
    return box_area > 0.f ? static_cast<float>(motion_px) / box_area : 0.f;
}

bool isPlausibleHandBox(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg,
                        const RoiMotionState* motion) {
    if (!cfg.box_sanity_enable || frame_w <= 0 || frame_h <= 0) {
        return true;
    }

    const float bw = box.width();
    const float bh = box.height();
    if (bw < static_cast<float>(cfg.yolo_min_box_px) ||
        bh < static_cast<float>(cfg.yolo_min_box_px)) {
        return false;
    }

    const float frame_area = static_cast<float>(frame_w) * static_cast<float>(frame_h);
    const float area_ratio = box.area() / frame_area;
    if (area_ratio < cfg.yolo_min_area_ratio || area_ratio > cfg.box_max_area_ratio) {
        return false;
    }

    const float w_ratio = bw / static_cast<float>(frame_w);
    const float h_ratio = bh / static_cast<float>(frame_h);
    if (w_ratio > cfg.box_max_width_ratio || h_ratio > cfg.box_max_height_ratio) {
        return false;
    }

    const float aspect = bw / std::max(bh, 1.f);
    if (aspect < cfg.box_min_aspect_ratio || aspect > cfg.box_max_aspect_ratio) {
        return false;
    }

    if (motion && cfg.box_motion_overlap_min > 0.f) {
        const float overlap = boxMotionOverlap(box, frame_w, frame_h, *motion);
        if (overlap < cfg.box_motion_overlap_min) {
            return false;
        }
    }

    return true;
}

void filterHandDetections(std::vector<HandDetection>& dets, int frame_w, int frame_h,
                          const AppConfig& cfg, const RoiMotionState* motion) {
    dets.erase(std::remove_if(dets.begin(), dets.end(),
                               [&](const HandDetection& d) {
                                   return !isPlausibleHandBox(d.box, frame_w, frame_h, cfg,
                                                              motion);
                               }),
               dets.end());
}

}  // namespace fridge
