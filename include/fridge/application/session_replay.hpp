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
    void saveEventJson(int session_id, const InteractionRecord& record,
                       const std::string& event_json);

private:
    std::string sessionDir(int session_id) const;
    bool ensureDir(const std::string& path) const;

    std::string base_dir_;
};

}  // namespace fridge
