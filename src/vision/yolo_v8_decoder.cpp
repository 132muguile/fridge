#include "fridge/vision/yolo_v8_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace fridge {
namespace {

float sigmoid(float x) {
    x = std::max(-50.f, std::min(50.f, x));
    return 1.f / (1.f + std::exp(-x));
}

float toProbability(float raw) {
    if (raw >= 0.f && raw <= 1.f) {
        return raw;
    }
    return sigmoid(raw);
}

float boxIou(const Detection& a, const Detection& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
    const float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    const float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

std::vector<Detection> nms(std::vector<Detection> dets, float nms_thresh) {
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    std::vector<bool> removed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        kept.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (!removed[j] && boxIou(dets[i], dets[j]) > nms_thresh) {
                removed[j] = true;
            }
        }
    }
    return kept;
}

bool validBox(const Detection& d, int origin_w, int origin_h, int min_box_px, float min_area_ratio,
              float max_area_ratio) {
    const float bw = d.x2 - d.x1;
    const float bh = d.y2 - d.y1;
    const float min_side = static_cast<float>(std::max(1, min_box_px));
    if (bw < min_side || bh < min_side) {
        return false;
    }
    const float area = bw * bh;
    const float frame_area = static_cast<float>(origin_w) * static_cast<float>(origin_h);
    if (frame_area <= 0.f) {
        return false;
    }
    const float ratio = area / frame_area;
    return ratio >= min_area_ratio && ratio <= max_area_ratio;
}

}  // namespace

HandDetection toHandDetection(const Detection& d) {
    HandDetection h;
    h.class_id = d.class_id;
    h.score = d.score;
    h.box = {d.x1, d.y1, d.x2, d.y2};
    return h;
}

namespace {

float maxClassScore(const float* data,
                    int num_boxes,
                    int num_classes,
                    bool box_major) {
    const int stride = 4 + num_classes;
    auto at = [&](int ch, int box) -> float {
        if (box_major) {
            return data[box * stride + ch];
        }
        return data[static_cast<size_t>(ch) * static_cast<size_t>(num_boxes) +
               static_cast<size_t>(box)];
    };

    float max_score = 0.f;
    for (int i = 0; i < num_boxes; ++i) {
        for (int c = 0; c < num_classes; ++c) {
            max_score = std::max(max_score, toProbability(at(4 + c, i)));
        }
    }
    return max_score;
}

}  // namespace

LayoutScoreProbe YoloV8Decoder::probeLayoutScores(const InferOutput& output) const {
    LayoutScoreProbe p;
    const auto& yolo = output.yolo;
    if (output.tensor.empty() || yolo.num_boxes <= 0 || yolo.num_classes <= 0) {
        return p;
    }

    const float* data = output.tensor.data();
    p.tensor_elems = output.tensor.size();
    p.tensor_min = output.tensor[0];
    p.tensor_max = output.tensor[0];
    for (float v : output.tensor) {
        p.tensor_min = std::min(p.tensor_min, v);
        p.tensor_max = std::max(p.tensor_max, v);
    }

    const int num_boxes = yolo.num_boxes;
    const int num_classes = yolo.num_classes;
    const int stride = 4 + num_classes;
    const int cls_ch = 4;

    p.ch_major_max = maxClassScore(data, num_boxes, num_classes, false);
    p.box_major_max = maxClassScore(data, num_boxes, num_classes, true);

    p.raw_cls_ch0 = data[static_cast<size_t>(cls_ch) * static_cast<size_t>(num_boxes)];
    p.raw_cls_bm0 = data[cls_ch + 0 * stride];

    return p;
}

float YoloV8Decoder::probeMaxScore(const InferOutput& output) const {
    const auto probe = probeLayoutScores(output);
    return output.yolo.box_major_layout ? probe.box_major_max : probe.ch_major_max;
}

void YoloV8Decoder::dumpCandidates(const InferOutput& output, int origin_w, int origin_h,
                                   int top_n) const {
    const auto& yolo = output.yolo;
    const auto& in = output.input;
    if (output.tensor.empty() || yolo.num_boxes <= 0 || yolo.num_classes <= 0) {
        std::cout << "[decode-dump] empty tensor\n";
        return;
    }

    const float* data = output.tensor.data();
    const int num_boxes = yolo.num_boxes;
    const int num_classes = yolo.num_classes;
    const int stride = 4 + num_classes;
    const int cls_ch = 4;  // single-class hand model: channel 4 is the score
    const bool letterbox = output.letterbox.enabled && output.letterbox.scale > 1e-6f;

    {
        const size_t n = output.tensor.size();
        std::cout << "[decode-dump] raw tensor head:";
        for (size_t k = 0; k < 12 && k < n; ++k) {
            std::cout << " " << output.tensor[k];
        }
        std::cout << "\n[decode-dump] raw tensor tail:";
        for (size_t k = (n > 12 ? n - 12 : 0); k < n; ++k) {
            std::cout << " " << output.tensor[k];
        }
        // count zeros in the ch-major conf block [4*N .. 5*N)
        size_t conf_zeros = 0;
        const size_t conf_begin = static_cast<size_t>(cls_ch) * static_cast<size_t>(num_boxes);
        for (size_t k = conf_begin; k < conf_begin + num_boxes && k < n; ++k) {
            if (output.tensor[k] == 0.f) {
                ++conf_zeros;
            }
        }
        std::cout << "\n[decode-dump] ch-major conf-block[" << conf_begin << ".." << conf_begin + num_boxes
                  << ") zeros=" << conf_zeros << "/" << num_boxes << "\n";
    }
    const float lb_scale = output.letterbox.scale;
    const float lb_pad_x = static_cast<float>(output.letterbox.pad_x);
    const float lb_pad_y = static_cast<float>(output.letterbox.pad_y);

    for (int layout = 0; layout < 2; ++layout) {
        const bool box_major = (layout == 1);
        auto at = [&](int ch, int box) -> float {
            if (box_major) {
                return data[static_cast<size_t>(box) * stride + ch];
            }
            return data[static_cast<size_t>(ch) * static_cast<size_t>(num_boxes) +
                   static_cast<size_t>(box)];
        };

        // Per-channel min/max. The SCORE channel is the one entirely within [0,1].
        // Coordinate channels (cx,cy,w,h) will span up to ~input size (416).
        std::cout << "[decode-dump] layout=" << (box_major ? "box-major" : "ch-major")
                  << " per-channel [min,max] over " << num_boxes << " boxes:\n";
        int unit_channel = -1;
        for (int c = 0; c < stride; ++c) {
            float cmin = at(c, 0);
            float cmax = at(c, 0);
            int in_unit = 0;
            for (int i = 0; i < num_boxes; ++i) {
                const float v = at(c, i);
                cmin = std::min(cmin, v);
                cmax = std::max(cmax, v);
                if (v >= -0.01f && v <= 1.01f) {
                    ++in_unit;
                }
            }
            const bool looks_prob = (in_unit == num_boxes) && cmax > 0.f;
            const bool looks_logit = cmin < -0.01f;  // coords are >=0, only score can be negative
            if ((looks_prob || looks_logit) && unit_channel < 0) {
                unit_channel = c;
            }
            const char* tag = looks_prob ? "  <== SCORE candidate (prob 0..1)"
                                         : (looks_logit ? "  <== SCORE candidate (logit, has negatives)"
                                                        : "");
            std::cout << "    ch" << c << " [" << cmin << ", " << cmax << "] in[0,1]=" << in_unit
                      << "/" << num_boxes << tag << "\n";
        }
        if (unit_channel >= 0) {
            std::cout << "    => " << (box_major ? "box-major" : "ch-major")
                      << " score channel looks like ch" << unit_channel
                      << " (the other 4 are cx,cy,w,h)\n";
        }

        // Legacy channel-4 heuristic kept for continuity.
        int ch4_in_unit = 0;
        int ch4_gt_one = 0;
        float ch4_max = 0.f;
        for (int i = 0; i < num_boxes; ++i) {
            const float v = at(cls_ch, i);
            ch4_max = std::max(ch4_max, v);
            if (v >= -0.01f && v <= 1.01f) {
                ++ch4_in_unit;
            } else if (v > 1.01f) {
                ++ch4_gt_one;
            }
        }

        std::vector<int> idx(num_boxes);
        for (int i = 0; i < num_boxes; ++i) {
            idx[i] = i;
        }
        const int n = std::min(top_n, num_boxes);
        std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int a, int b) {
            return at(cls_ch, a) > at(cls_ch, b);
        });

        std::cout << "[decode-dump] layout=" << (box_major ? "box-major" : "ch-major")
                  << " ch4(score) in[0,1]=" << ch4_in_unit << "/" << num_boxes
                  << " gt1=" << ch4_gt_one << " ch4_max=" << ch4_max
                  << (ch4_gt_one > 0 ? "  <-- ch4 has coord-like values, likely WRONG layout"
                                     : "  <-- ch4 looks probability-like")
                  << "\n";

        for (int k = 0; k < n; ++k) {
            const int i = idx[k];
            float cx = at(0, i);
            float cy = at(1, i);
            float bw = at(2, i);
            float bh = at(3, i);
            const float score_raw = at(cls_ch, i);
            const float score = toProbability(score_raw);

            const float in_w = static_cast<float>(in.width);
            const float in_h = static_cast<float>(in.height);
            float ucx = cx, ucy = cy, ubw = bw, ubh = bh;
            if (cx <= 1.5f && cy <= 1.5f && bw <= 1.5f && bh <= 1.5f) {
                ucx = cx * in_w;
                ucy = cy * in_h;
                ubw = bw * in_w;
                ubh = bh * in_h;
            }
            float x1 = ucx - ubw * 0.5f;
            float y1 = ucy - ubh * 0.5f;
            float x2 = ucx + ubw * 0.5f;
            float y2 = ucy + ubh * 0.5f;
            if (letterbox) {
                x1 = (x1 - lb_pad_x) / lb_scale;
                y1 = (y1 - lb_pad_y) / lb_scale;
                x2 = (x2 - lb_pad_x) / lb_scale;
                y2 = (y2 - lb_pad_y) / lb_scale;
            }
            std::cout << "  #" << k << " box=" << i << " cx=" << cx << " cy=" << cy << " w=" << bw
                      << " h=" << bh << " score_raw=" << score_raw << " score=" << score
                      << " -> xyxy=(" << x1 << "," << y1 << "," << x2 << "," << y2 << ")\n";
        }
    }
    std::cout << "[decode-dump] in=" << in.width << "x" << in.height << " origin=" << origin_w
              << "x" << origin_h << " letterbox=" << (letterbox ? 1 : 0)
              << " scale=" << lb_scale << " pad=(" << lb_pad_x << "," << lb_pad_y << ")\n";
}

namespace {

bool useXyxyFormat(const std::string& fmt, float a, float b, float c, float d) {
    if (fmt == "xyxy") {
        return true;
    }
    if (fmt == "cxcywh") {
        return false;
    }
    // auto: 仅当明显是 xyxy（x2>x1, y2>y1，且宽高不像 cxcywh 的 w,h 那样可大于 cx）
    if (!(c > a + 1.f && d > b + 1.f && a >= 0.f && b >= 0.f)) {
        return false;
    }
    const float bw = c - a;
    const float bh = d - b;
    // cxcywh 常见误触: cx 很小但 w 很大 → 勿当 xyxy
    if (a < 80.f && bw > a * 1.5f) {
        return false;
    }
    return true;
}

}  // namespace

std::vector<Detection> YoloV8Decoder::decode(const InferOutput& output,
                                             int origin_w,
                                             int origin_h,
                                             float conf_thresh,
                                             float nms_thresh,
                                             int min_box_px,
                                             float min_area_ratio,
                                             float max_area_ratio,
                                             const std::string& bbox_format,
                                             int max_detections) const {
    std::vector<Detection> detections;
    const auto& yolo = output.yolo;
    const auto& in = output.input;
    if (output.tensor.empty() || yolo.num_boxes <= 0 || yolo.num_classes <= 0) {
        return detections;
    }

    const float* data = output.tensor.data();
    const int num_boxes = yolo.num_boxes;
    const int num_classes = yolo.num_classes;
    const int stride = 4 + num_classes;
    const bool letterbox = output.letterbox.enabled && output.letterbox.scale > 1e-6f;
    const float stretch_x =
        letterbox ? 1.f : static_cast<float>(origin_w) / static_cast<float>(in.width);
    const float stretch_y =
        letterbox ? 1.f : static_cast<float>(origin_h) / static_cast<float>(in.height);
    const float lb_scale = output.letterbox.scale;
    const float lb_pad_x = static_cast<float>(output.letterbox.pad_x);
    const float lb_pad_y = static_cast<float>(output.letterbox.pad_y);

    // hand_rk3566_fp16: cx,cy,w,h；布局由 rknn_output_layout 在 HandDetector 中写入 yolo.box_major_layout
    const bool box_major = yolo.box_major_layout;

    auto at = [&](int ch, int box) -> float {
        if (box_major) {
            return data[box * stride + ch];
        }
        return data[static_cast<size_t>(ch) * static_cast<size_t>(num_boxes) +
               static_cast<size_t>(box)];
    };

    detections.reserve(32);

    for (int i = 0; i < num_boxes; ++i) {
        int best_class = -1;
        float best_score = 0.f;
        for (int c = 0; c < num_classes; ++c) {
            const float prob = toProbability(at(4 + c, i));
            if (prob > best_score) {
                best_score = prob;
                best_class = c;
            }
        }
        if (best_score < conf_thresh) {
            continue;
        }

        const float in_w = static_cast<float>(in.width);
        const float in_h = static_cast<float>(in.height);

        const float v0 = at(0, i);
        const float v1 = at(1, i);
        const float v2 = at(2, i);
        const float v3 = at(3, i);

        float x1, y1, x2, y2;
        if (useXyxyFormat(bbox_format, v0, v1, v2, v3)) {
            x1 = v0;
            y1 = v1;
            x2 = v2;
            y2 = v3;
            if (x2 <= 1.5f && y2 <= 1.5f) {
                x1 *= in_w;
                y1 *= in_h;
                x2 *= in_w;
                y2 *= in_h;
            }
        } else {
            float cx = v0;
            float cy = v1;
            float bw = v2;
            float bh = v3;
            if (cx <= 1.5f && cy <= 1.5f && bw <= 1.5f && bh <= 1.5f) {
                cx *= in_w;
                cy *= in_h;
                bw *= in_w;
                bh *= in_h;
            }
            x1 = cx - bw * 0.5f;
            y1 = cy - bh * 0.5f;
            x2 = cx + bw * 0.5f;
            y2 = cy + bh * 0.5f;
        }

        const int clip_w =
            letterbox && output.letterbox.source_w > 0 ? output.letterbox.source_w : origin_w;
        const int clip_h =
            letterbox && output.letterbox.source_h > 0 ? output.letterbox.source_h : origin_h;

        if (letterbox) {
            x1 = (x1 - lb_pad_x) / lb_scale;
            y1 = (y1 - lb_pad_y) / lb_scale;
            x2 = (x2 - lb_pad_x) / lb_scale;
            y2 = (y2 - lb_pad_y) / lb_scale;
        } else {
            x1 *= stretch_x;
            y1 *= stretch_y;
            x2 *= stretch_x;
            y2 *= stretch_y;
        }
        x1 = std::max(0.f, std::min(x1, static_cast<float>(clip_w - 1)));
        y1 = std::max(0.f, std::min(y1, static_cast<float>(clip_h - 1)));
        x2 = std::max(0.f, std::min(x2, static_cast<float>(clip_w - 1)));
        y2 = std::max(0.f, std::min(y2, static_cast<float>(clip_h - 1)));

        Detection d{best_class, best_score, x1, y1, x2, y2};
        if (!validBox(d, origin_w, origin_h, min_box_px, min_area_ratio, max_area_ratio)) {
            continue;
        }
        detections.push_back(d);
    }

    auto kept = nms(std::move(detections), nms_thresh);
    const int cap = std::max(1, max_detections);
    if (static_cast<int>(kept.size()) > cap) {
        kept.resize(static_cast<size_t>(cap));
    }
    return kept;
}

}  // namespace fridge
