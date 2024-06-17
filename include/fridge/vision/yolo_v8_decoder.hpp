#pragma once

#include <string>
#include <vector>

#include "fridge/runtime/infer_output.hpp"
#include "fridge/vision/detection.hpp"

namespace fridge {

struct LayoutScoreProbe {
    float ch_major_max = 0.f;
    float box_major_max = 0.f;
    float tensor_min = 0.f;
    float tensor_max = 0.f;
    size_t tensor_elems = 0;
    // class channel index 4, anchor 0 — raw before sigmoid
    float raw_cls_ch0 = 0.f;
    float raw_cls_bm0 = 0.f;
};

class YoloV8Decoder {
public:
    LayoutScoreProbe probeLayoutScores(const InferOutput& output) const;

    float probeMaxScore(const InferOutput& output) const;

    // Diagnostic: dump top-N candidates for BOTH layouts (raw cx,cy,w,h,score + mapped xyxy),
    // plus a per-layout heuristic of how "probability-like" channel 4 is.
    void dumpCandidates(const InferOutput& output, int origin_w, int origin_h, int top_n) const;

    std::vector<Detection> decode(const InferOutput& output,
                                  int origin_w,
                                  int origin_h,
                                  float conf_thresh,
                                  float nms_thresh,
                                  int min_box_px = 12,
                                  float min_area_ratio = 0.0003f,
                                  float max_area_ratio = 0.45f,
                                  const std::string& bbox_format = "cxcywh",
                                  int max_detections = 6) const;
};

}  // namespace fridge
