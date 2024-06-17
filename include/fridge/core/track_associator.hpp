#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace fridge {

/** One track-to-detection assignment. */
struct TrackAssocPair {
    int track_idx = -1;
    int det_idx = -1;
    float score = 0.f;
};

/**
 * Max-weight bipartite matching (Hungarian on negated scores).
 * score_matrix[track][det] < min_score entries are treated as impossible.
 */
std::vector<TrackAssocPair> hungarianMaxAssign(const std::vector<std::vector<float>>& score_matrix,
                                               float min_score);

/**
 * ByteTrack-style two-stage association: high-score detections first, then low-score
 * to unmatched tracks. Uses Hungarian within each stage.
 */
std::vector<TrackAssocPair> byteTrackAssociate(
    int num_tracks, int num_dets,
    const std::function<float(int track_idx, int det_idx)>& score_fn,
    const std::function<bool(int det_idx)>& is_high_det, float min_score);

}  // namespace fridge
