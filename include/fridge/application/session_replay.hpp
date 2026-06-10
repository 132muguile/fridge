#pragma once

#include "fridge/session/interaction_types.hpp"

#include <opencv2/core.hpp>
#include <string>

namespace fridge {

/** Persist per-session before/after frames + event.json for offline replay. */
class SessionReplayWriter {
public:
    explicit SessionReplayWriter(std::string base_dir = "logs/sessions");

    void setBaseDir(std::string base_dir);
    void saveOpenFrame(int session_id, const cv::Mat& bgr);
    void saveClosedFrame(int session_id, const cv::Mat& bgr);
    /** Frozen snapshots for one review_queue entry (do not overwrite session-level before/after). */
    void saveReviewEntryFrames(int session_id, int entry_id, const cv::Mat& before_bgr,
                               const cv::Mat& after_bgr);
    void saveEventJson(int session_id, const InteractionRecord& record,
                       const std::string& event_json);

    static std::string reviewEntryBeforePath(const std::string& base_dir, int session_id,
                                             int entry_id);
    static std::string reviewEntryAfterPath(const std::string& base_dir, int session_id,
                                            int entry_id);
    static bool sessionFrameExists(const std::string& base_dir, int session_id,
                                   const char* frame_name);

private:
    std::string sessionDir(int session_id) const;
    bool ensureDir(const std::string& path) const;

    std::string base_dir_;
};

}  // namespace fridge
