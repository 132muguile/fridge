#include "fridge/core/track_associator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace fridge {
namespace {

constexpr float kImpossible = -1e6f;

std::vector<TrackAssocPair> hungarianMinCost(const std::vector<std::vector<float>>& cost) {
    const int n = static_cast<int>(cost.size());
    if (n == 0) {
        return {};
    }
    const int m = static_cast<int>(cost[0].size());
    if (m == 0) {
        return {};
    }

    const int dim = std::max(n, m);
    std::vector<std::vector<float>> a(static_cast<size_t>(dim),
                                      std::vector<float>(static_cast<size_t>(dim), 0.f));
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            if (i < n && j < m) {
                a[static_cast<size_t>(i)][static_cast<size_t>(j)] = cost[static_cast<size_t>(i)][static_cast<size_t>(j)];
            } else {
                a[static_cast<size_t>(i)][static_cast<size_t>(j)] = 0.f;
            }
        }
    }

    std::vector<float> u(static_cast<size_t>(dim + 1), 0.f);
    std::vector<float> v(static_cast<size_t>(dim + 1), 0.f);
    std::vector<int> p(static_cast<size_t>(dim + 1), 0);
    std::vector<int> way(static_cast<size_t>(dim + 1), 0);

    for (int i = 1; i <= dim; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<float> minv(static_cast<size_t>(dim + 1),
                                std::numeric_limits<float>::infinity());
        std::vector<char> used(static_cast<size_t>(dim + 1), false);
        do {
            used[static_cast<size_t>(j0)] = true;
            const int i0 = p[static_cast<size_t>(j0)];
            float delta = std::numeric_limits<float>::infinity();
            int j1 = 0;
            for (int j = 1; j <= dim; ++j) {
                if (used[static_cast<size_t>(j)]) {
                    continue;
                }
                const float cur = a[static_cast<size_t>(i0 - 1)][static_cast<size_t>(j - 1)] -
                                  u[static_cast<size_t>(i0)] - v[static_cast<size_t>(j)];
                if (cur < minv[static_cast<size_t>(j)]) {
                    minv[static_cast<size_t>(j)] = cur;
                    way[static_cast<size_t>(j)] = j0;
                }
                if (minv[static_cast<size_t>(j)] < delta) {
                    delta = minv[static_cast<size_t>(j)];
                    j1 = j;
                }
            }
            for (int j = 0; j <= dim; ++j) {
                if (used[static_cast<size_t>(j)]) {
                    u[static_cast<size_t>(p[static_cast<size_t>(j)])] += delta;
                    v[static_cast<size_t>(j)] -= delta;
                } else {
                    minv[static_cast<size_t>(j)] -= delta;
                }
            }
            j0 = j1;
        } while (p[static_cast<size_t>(j0)] != 0);

        do {
            const int j1 = way[static_cast<size_t>(j0)];
            p[static_cast<size_t>(j0)] = p[static_cast<size_t>(j1)];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<TrackAssocPair> out;
    for (int j = 1; j <= m; ++j) {
        const int i = p[static_cast<size_t>(j)];
        if (i > 0 && i <= n && j <= m) {
            TrackAssocPair pair;
            pair.track_idx = i - 1;
            pair.det_idx = j - 1;
            pair.score = cost[static_cast<size_t>(i - 1)][static_cast<size_t>(j - 1)];
            out.push_back(pair);
        }
    }
    return out;
}

std::vector<TrackAssocPair> assignStage(int num_tracks, const std::vector<int>& det_indices,
                                        const std::function<float(int, int)>& score_fn,
                                        const std::vector<bool>& track_available, float min_score) {
    std::vector<int> track_list;
    track_list.reserve(static_cast<size_t>(num_tracks));
    for (int ti = 0; ti < num_tracks; ++ti) {
        if (track_available[static_cast<size_t>(ti)]) {
            track_list.push_back(ti);
        }
    }
    if (track_list.empty() || det_indices.empty()) {
        return {};
    }

    std::vector<std::vector<float>> scores(static_cast<size_t>(track_list.size()));
    for (size_t ri = 0; ri < track_list.size(); ++ri) {
        scores[ri].resize(det_indices.size(), kImpossible);
        for (size_t cj = 0; cj < det_indices.size(); ++cj) {
            const float s = score_fn(track_list[ri], det_indices[cj]);
            if (s >= min_score) {
                scores[ri][cj] = s;
            }
        }
    }

    std::vector<std::vector<float>> cost(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        cost[i].resize(scores[i].size());
        for (size_t j = 0; j < scores[i].size(); ++j) {
            cost[i][j] = scores[i][j] >= min_score ? -scores[i][j] : 1e5f;
        }
    }

    const auto hung = hungarianMinCost(cost);
    std::vector<TrackAssocPair> out;
    out.reserve(hung.size());
    for (const auto& h : hung) {
        if (h.track_idx < 0 || h.det_idx < 0) {
            continue;
        }
        const float raw = scores[static_cast<size_t>(h.track_idx)][static_cast<size_t>(h.det_idx)];
        if (raw < min_score) {
            continue;
        }
        TrackAssocPair pair;
        pair.track_idx = track_list[static_cast<size_t>(h.track_idx)];
        pair.det_idx = det_indices[static_cast<size_t>(h.det_idx)];
        pair.score = raw;
        out.push_back(pair);
    }
    return out;
}

}  // namespace

std::vector<TrackAssocPair> hungarianMaxAssign(const std::vector<std::vector<float>>& score_matrix,
                                               float min_score) {
    if (score_matrix.empty()) {
        return {};
    }
    std::vector<std::vector<float>> cost(score_matrix.size());
    for (size_t i = 0; i < score_matrix.size(); ++i) {
        cost[i].resize(score_matrix[i].size());
        for (size_t j = 0; j < score_matrix[i].size(); ++j) {
            cost[i][j] = score_matrix[i][j] >= min_score ? -score_matrix[i][j] : 1e5f;
        }
    }
    const auto hung = hungarianMinCost(cost);
    std::vector<TrackAssocPair> out;
    for (const auto& h : hung) {
        if (h.track_idx < 0 || h.det_idx < 0) {
            continue;
        }
        if (static_cast<size_t>(h.track_idx) >= score_matrix.size() ||
            static_cast<size_t>(h.det_idx) >= score_matrix[static_cast<size_t>(h.track_idx)].size()) {
            continue;
        }
        const float raw =
            score_matrix[static_cast<size_t>(h.track_idx)][static_cast<size_t>(h.det_idx)];
        if (raw < min_score) {
            continue;
        }
        TrackAssocPair pair;
        pair.track_idx = h.track_idx;
        pair.det_idx = h.det_idx;
        pair.score = raw;
        out.push_back(pair);
    }
    return out;
}

std::vector<TrackAssocPair> byteTrackAssociate(
    int num_tracks, int num_dets,
    const std::function<float(int track_idx, int det_idx)>& score_fn,
    const std::function<bool(int det_idx)>& is_high_det, float min_score) {
    std::vector<int> high_dets;
    std::vector<int> low_dets;
    for (int di = 0; di < num_dets; ++di) {
        if (is_high_det(di)) {
            high_dets.push_back(di);
        } else {
            low_dets.push_back(di);
        }
    }

    std::vector<bool> track_avail(static_cast<size_t>(std::max(0, num_tracks)), true);
    std::vector<bool> det_used(static_cast<size_t>(std::max(0, num_dets)), false);
    std::vector<TrackAssocPair> all;

    for (int stage = 0; stage < 2; ++stage) {
        const std::vector<int>& dets = (stage == 0) ? high_dets : low_dets;
        std::vector<int> avail_dets;
        avail_dets.reserve(dets.size());
        for (int di : dets) {
            if (!det_used[static_cast<size_t>(di)]) {
                avail_dets.push_back(di);
            }
        }
        const auto stage_pairs = assignStage(num_tracks, avail_dets, score_fn, track_avail, min_score);
        for (const auto& p : stage_pairs) {
            all.push_back(p);
            track_avail[static_cast<size_t>(p.track_idx)] = false;
            det_used[static_cast<size_t>(p.det_idx)] = true;
        }
    }
    return all;
}

}  // namespace fridge
