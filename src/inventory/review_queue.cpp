#include "fridge/inventory/review_queue.hpp"

#include "fridge/core/types.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <cstring>
#include <sys/stat.h>

namespace fridge {
namespace {

bool ensureParentDir(const std::string& file_path) {
    const auto slash = file_path.find_last_of('/');
    if (slash == std::string::npos) {
        return true;
    }
    const std::string dir = file_path.substr(0, slash);
    if (dir.empty()) {
        return true;
    }
    std::string built;
    for (size_t i = 0; i < dir.size(); ++i) {
        if (dir[i] == '/' && !built.empty()) {
            mkdir(built.c_str(), 0755);
        }
        built.push_back(dir[i]);
    }
    mkdir(built.c_str(), 0755);
    return true;
}

int countLines(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return 0;
    }
    int n = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            ++n;
        }
    }
    return n;
}

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) {
        --b;
    }
    return s.substr(a, b - a);
}

int extractIntAfter(const std::string& line, const char* key) {
    const size_t pos = line.find(key);
    if (pos == std::string::npos) {
        return 0;
    }
    return std::stoi(line.substr(pos + std::strlen(key)));
}

std::string extractQuoted(const std::string& line, const char* key) {
    const size_t pos = line.find(key);
    if (pos == std::string::npos) {
        return {};
    }
    const size_t q1 = line.find('"', pos + std::strlen(key));
    const size_t q2 = line.find('"', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos) {
        return {};
    }
    return line.substr(q1 + 1, q2 - q1 - 1);
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') {
            out += "\\\"";
        } else if (c == '\\') {
            out += "\\\\";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

ReviewQueueEntry parseEntryLine(const std::string& line, int id) {
    ReviewQueueEntry e;
    e.id = id;
    e.raw_line = line;
    e.reason = extractQuoted(line, "\"reason\"");
    e.session_id = extractIntAfter(line, "\"session_id\":");

    const size_t rec_pos = line.find("\"record\":");
    const std::string rec = rec_pos != std::string::npos ? line.substr(rec_pos) : line;
    e.timestamp_ms = extractIntAfter(rec, "\"ts\":");

    const size_t ce_pos = line.find("\"confirmed_event\":");
    if (ce_pos != std::string::npos) {
        const size_t ce_end = line.find("},\"inventory_delta\"", ce_pos);
        const std::string ce = ce_end != std::string::npos
                                   ? line.substr(ce_pos, ce_end - ce_pos + 1)
                                   : line.substr(ce_pos);
        e.confirmed_type = extractQuoted(ce, "\"type\"");
        e.class_name = extractQuoted(ce, "\"class\"");
        e.quantity = extractIntAfter(ce, "\"quantity\":");
        if (e.quantity <= 0) {
            e.quantity = 1;
        }
    }

    const size_t d_pos = line.find("\"item_delta\":");
    if (d_pos != std::string::npos) {
        const std::string delta = line.substr(d_pos);
        if (e.class_name.empty()) {
            e.class_name = extractQuoted(delta, "\"class\"");
        }
        e.item_delta = extractIntAfter(delta, "\"delta\":");
    }

    return e;
}

}  // namespace

ReviewQueue::ReviewQueue(std::string path) : path_(std::move(path)) { reloadCount(); }

void ReviewQueue::setPath(std::string path) {
    path_ = std::move(path);
    reloadCount();
}

void ReviewQueue::reloadCount() { count_ = countLines(path_); }

void ReviewQueue::append(const std::string& record_json, int session_id,
                         const std::string& reason) {
    if (path_.empty() || reason.empty() || record_json.empty()) {
        return;
    }
    ensureParentDir(path_);
    std::ostringstream os;
    os << "{\"queue_type\":\"needs_review\""
       << ",\"reason\":\"" << reason << "\""
       << ",\"session_id\":" << session_id << ",\"record\":" << record_json << "}\n";
    std::ofstream out(path_, std::ios::app);
    if (!out) {
        std::cerr << "[review_queue] cannot write " << path_ << "\n";
        return;
    }
    out << os.str();
    ++count_;
    std::cout << "[review_queue] +" << reason << " session=" << session_id
              << " total=" << count_ << "\n";
}

std::vector<ReviewQueueEntry> ReviewQueue::listEntries(int max_entries) const {
    std::vector<ReviewQueueEntry> out;
    if (path_.empty() || max_entries <= 0) {
        return out;
    }
    std::ifstream in(path_);
    if (!in) {
        return out;
    }
    std::string line;
    int id = 0;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        out.push_back(parseEntryLine(line, id));
        ++id;
        if (static_cast<int>(out.size()) >= max_entries) {
            break;
        }
    }
    return out;
}

std::string ReviewQueue::entriesJson(int max_entries) const {
    const auto entries = listEntries(max_entries);
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        const auto& e = entries[i];
        os << "{\"id\":" << e.id << ",\"reason\":\"" << jsonEscape(e.reason) << "\""
           << ",\"session_id\":" << e.session_id << ",\"ts\":" << e.timestamp_ms
           << ",\"confirmed_type\":\"" << jsonEscape(e.confirmed_type) << "\""
           << ",\"class\":\"" << jsonEscape(e.class_name) << "\""
           << ",\"quantity\":" << e.quantity << ",\"item_delta\":" << e.item_delta << "}";
    }
    os << "]";
    return os.str();
}

std::optional<ReviewQueueEntry> ReviewQueue::entryAt(int id) const {
    if (id < 0 || path_.empty()) {
        return std::nullopt;
    }
    std::ifstream in(path_);
    if (!in) {
        return std::nullopt;
    }
    std::string line;
    int cur = 0;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        if (cur == id) {
            return parseEntryLine(line, id);
        }
        ++cur;
    }
    return std::nullopt;
}

bool ReviewQueue::removeAt(int id) {
    if (id < 0 || path_.empty()) {
        return false;
    }
    std::ifstream in(path_);
    if (!in) {
        return false;
    }
    std::vector<std::string> lines;
    std::string line;
    int cur = 0;
    bool found = false;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        if (cur == id) {
            found = true;
            ++cur;
            continue;
        }
        lines.push_back(line);
        ++cur;
    }
    if (!found) {
        return false;
    }
    ensureParentDir(path_);
    std::ofstream out(path_, std::ios::trunc);
    if (!out) {
        std::cerr << "[review_queue] cannot rewrite " << path_ << "\n";
        return false;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        out << lines[i];
        if (i + 1 < lines.size()) {
            out << "\n";
        }
    }
    if (!lines.empty()) {
        out << "\n";
    }
    reloadCount();
    std::cout << "[review_queue] removed id=" << id << " remaining=" << count_ << "\n";
    return true;
}

}  // namespace fridge
