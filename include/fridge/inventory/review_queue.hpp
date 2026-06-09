#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace fridge {

struct ReviewQueueEntry {
    int id = 0;
    int session_id = 0;
    int64_t timestamp_ms = 0;
    std::string reason;
    std::string confirmed_type;
    std::string class_name;
    int quantity = 0;
    int item_delta = 0;
    std::string raw_line;
};

/** Append-only human review queue (data/review_queue.jsonl). */
class ReviewQueue {
public:
    explicit ReviewQueue(std::string path = "data/review_queue.jsonl");

    void setPath(std::string path);
    /** @param record_json one JSON object (no trailing newline). */
    void append(const std::string& record_json, int session_id, const std::string& reason);
    int count() const { return count_; }
    void reloadCount();

    std::vector<ReviewQueueEntry> listEntries(int max_entries = 20) const;
    std::string entriesJson(int max_entries = 20) const;
    std::optional<ReviewQueueEntry> entryAt(int id) const;
    bool removeAt(int id);

private:
    std::string path_;
    int count_ = 0;
};

}  // namespace fridge
