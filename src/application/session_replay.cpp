#include "fridge/application/session_replay.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/stat.h>

#include "fridge/core/types.hpp"
#include "fridge/vision/debug_image_save.hpp"

namespace fridge {

SessionReplayWriter::SessionReplayWriter(std::string base_dir)
    : base_dir_(std::move(base_dir)) {}

void SessionReplayWriter::setBaseDir(std::string base_dir) { base_dir_ = std::move(base_dir); }

std::string SessionReplayWriter::sessionDir(int session_id) const {
    std::ostringstream os;
    os << base_dir_ << "/session_" << session_id;
    return os.str();
}

bool SessionReplayWriter::ensureDir(const std::string& path) const {
    if (path.empty()) {
        return false;
    }
    std::string built;
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i] == '/' && !built.empty()) {
            mkdir(built.c_str(), 0755);
        }
        built.push_back(path[i]);
    }
    mkdir(built.c_str(), 0755);
    return true;
}

void SessionReplayWriter::saveOpenFrame(int session_id, const cv::Mat& bgr) {
    if (base_dir_.empty() || bgr.empty()) {
        return;
    }
    const std::string dir = sessionDir(session_id);
    ensureDir(dir);
    const std::string path = dir + "/before.ppm";
    if (saveDebugImage(path, bgr, false)) {
        std::cout << "[session_replay] saved " << path << "\n";
    }
}

void SessionReplayWriter::saveClosedFrame(int session_id, const cv::Mat& bgr) {
    if (base_dir_.empty() || bgr.empty()) {
        return;
    }
    const std::string dir = sessionDir(session_id);
    ensureDir(dir);
    const std::string path = dir + "/after.ppm";
    if (saveDebugImage(path, bgr, false)) {
        std::cout << "[session_replay] saved " << path << "\n";
    }
}

std::string SessionReplayWriter::reviewEntryBeforePath(const std::string& base_dir, int session_id,
                                                       int entry_id) {
    std::ostringstream os;
    os << base_dir << "/session_" << session_id << "/review_" << entry_id << "_before.ppm";
    return os.str();
}

std::string SessionReplayWriter::reviewEntryAfterPath(const std::string& base_dir, int session_id,
                                                      int entry_id) {
    std::ostringstream os;
    os << base_dir << "/session_" << session_id << "/review_" << entry_id << "_after.ppm";
    return os.str();
}

bool SessionReplayWriter::sessionFrameExists(const std::string& base_dir, int session_id,
                                             const char* frame_name) {
    if (base_dir.empty() || session_id <= 0 || frame_name == nullptr) {
        return false;
    }
    std::ostringstream os;
    os << base_dir << "/session_" << session_id << "/" << frame_name << ".ppm";
    struct stat st {};
    return stat(os.str().c_str(), &st) == 0 && st.st_size > 0;
}

void SessionReplayWriter::saveReviewEntryFrames(int session_id, int entry_id,
                                                const cv::Mat& before_bgr,
                                                const cv::Mat& after_bgr) {
    if (base_dir_.empty() || session_id <= 0 || entry_id < 0) {
        return;
    }
    const std::string dir = sessionDir(session_id);
    ensureDir(dir);
    if (!before_bgr.empty()) {
        const std::string path = dir + "/review_" + std::to_string(entry_id) + "_before.ppm";
        if (saveDebugImage(path, before_bgr, false)) {
            std::cout << "[session_replay] saved " << path << "\n";
        }
    }
    if (!after_bgr.empty()) {
        const std::string path = dir + "/review_" + std::to_string(entry_id) + "_after.ppm";
        if (saveDebugImage(path, after_bgr, false)) {
            std::cout << "[session_replay] saved " << path << "\n";
        }
    }
}

void SessionReplayWriter::saveEventJson(int session_id, const InteractionRecord& record,
                                        const std::string& event_json) {
    if (base_dir_.empty() || event_json.empty()) {
        return;
    }
    const std::string dir = sessionDir(session_id);
    ensureDir(dir);
    const std::string path = dir + "/event.json";
    std::ofstream out(path);
    if (!out) {
        std::cerr << "[session_replay] cannot write " << path << "\n";
        return;
    }
    out << event_json;
    std::cout << "[session_replay] saved " << path << " session=" << session_id
              << " confirmed="
              << (record.confirmed ? fridgeEventTypeName(record.confirmed->type) : "none") << "\n";
}

}  // namespace fridge
