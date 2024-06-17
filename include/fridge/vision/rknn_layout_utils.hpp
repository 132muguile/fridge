#pragma once

#include "fridge/runtime/infer_output.hpp"
#include "fridge/vision/yolo_v8_decoder.hpp"

#include <iostream>
#include <string>

namespace fridge {

constexpr float kDeadClassScoreEpsilon = 1e-6f;
constexpr float kGeometrySignalMin = 1.5f;
constexpr float kBogusBoxMajorScoreMin = 0.5f;

enum class RknnModelLayoutFallback {
    FromTensor,
    BoxMajor,
};

/** ch-major class scores near zero while geometry channels carry signal. */
inline bool classificationChannelsDead(const LayoutScoreProbe& probe) {
    return probe.ch_major_max <= kDeadClassScoreEpsilon && probe.tensor_max > kGeometrySignalMin;
}

/** box-major scores look valid but ch-major class channel is dead (wrong layout). */
inline bool bogusBoxMajorScores(const LayoutScoreProbe& probe) {
    return probe.ch_major_max <= kDeadClassScoreEpsilon &&
           probe.box_major_max > kBogusBoxMajorScoreMin;
}

enum class RknnLayoutIssue {
    DeadClassification,
    BogusBoxMajor,
};

/** Log a one-time stderr warning when RKNN export/layout looks broken. */
inline void warnRknnLayoutIssueOnce(bool& warned_flag, const char* detector_tag,
                                    const std::string& model_path,
                                    const LayoutScoreProbe& probe, RknnLayoutIssue issue) {
    if (warned_flag) {
        return;
    }
    warned_flag = true;
    if (issue == RknnLayoutIssue::BogusBoxMajor) {
        std::cerr << "[" << detector_tag << "] *** RKNN classification channels are ALL ZERO (ch4+) "
                     "while box channels have data (tensor_max=" << probe.tensor_max
                  << "). The model '" << model_path
                  << "' is mis-converted: do NOT use box-major (it reads coords as scores "
                     "and causes fake detections). Re-export the .rknn with classification "
                     "branch intact; verify ONNX class scores with onnxruntime first.\n";
        return;
    }
    std::cerr << "[" << detector_tag << "] *** RKNN confidence channel is ALL ZERO (ch-major ch4) "
                 "while box channels have data (tensor_max=" << probe.tensor_max << "). The model '"
              << model_path
              << "' is mis-converted: the classification branch was dropped. Decode cannot "
                 "recover scores — the .rknn must be re-exported. Verify the ONNX conf channel "
                 "with onnxruntime, then reconvert.\n";
}

/** Parse rknn_output_layout / item_rknn_output_layout config string. */
bool resolveRknnBoxMajorLayout(const std::string& mode, bool model_box_major, bool& box_major_out,
                               const char* detector_tag, RknnModelLayoutFallback fallback);

/** Apply config layout override onto RKNN decode output metadata. */
void applyRknnOutputLayout(InferOutput& output, const std::string& layout_mode,
                           bool model_box_major, const char* detector_tag,
                           RknnModelLayoutFallback fallback);

}  // namespace fridge
