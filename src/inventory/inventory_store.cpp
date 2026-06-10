#include "fridge/inventory/inventory_store.hpp"

#include "fridge/core/types.hpp"
#include "fridge/inventory/item_diff.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/stat.h>

namespace fridge {

namespace {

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

float extractFloatAfter(const std::string& line, const char* key) {
    const size_t pos = line.find(key);
    if (pos == std::string::npos) {
        return 0.f;
    }
    return std::stof(line.substr(pos + std::strlen(key)));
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

bool hasPendingForClass(const std::vector<PendingAction>& pending, const std::string& cls,
                        FridgeEventType intent) {
    for (const auto& p : pending) {
        if (p.class_name == cls && p.intent == intent) {
            return true;
        }
    }
    return false;
}

}  // namespace

InventoryStore::InventoryStore(const AppConfig& cfg) : cfg_(cfg) {}

InventoryItem* InventoryStore::findItem(const std::string& category) {
    for (auto& it : items_) {
        if (it.category == category) {
            return &it;
        }
    }
    return nullptr;
}

const InventoryItem* InventoryStore::findItem(const std::string& category) const {
    for (const auto& it : items_) {
        if (it.category == category) {
            return &it;
        }
    }
    return nullptr;
}

bool InventoryStore::load(const std::string& path) {
    path_ = path;
    items_.clear();
    pending_review_.clear();
    pending_actions_.clear();
    last_closed_baseline_.clear();
    new_class_seen_streak_.clear();
    std::ifstream in(path);
    if (!in) {
        return false;
    }

    InventoryItem cur;
    bool in_item = false;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.find("\"category\"") != std::string::npos ||
            line.find("\"class\"") != std::string::npos) {
            if (in_item) {
                items_.push_back(cur);
            }
            cur = {};
            in_item = true;
            if (line.find("\"class\"") != std::string::npos) {
                cur.category = extractQuoted(line, "\"class\"");
            } else {
                cur.category = extractQuoted(line, "\"category\"");
            }
            cur.name = cur.category;
            cur.confidence = 0.75f;
        } else if (in_item && line.find("\"category\"") != std::string::npos) {
            cur.category = extractQuoted(line, "\"category\"");
            if (cur.name.empty()) {
                cur.name = cur.category;
            }
        } else if (in_item && line.find("\"name\"") != std::string::npos) {
            cur.name = extractQuoted(line, "\"name\"");
        } else if (in_item && line.find("\"quantity\"") != std::string::npos) {
            cur.quantity = extractIntAfter(line, "\"quantity\":");
        } else if (in_item && line.find("\"confidence\"") != std::string::npos) {
            cur.confidence = extractFloatAfter(line, "\"confidence\":");
        } else if (in_item && line.find("\"missing_streak\"") != std::string::npos) {
            cur.missing_streak = extractIntAfter(line, "\"missing_streak\":");
        } else if (in_item && line.find("\"last_seen_closed_scan\"") != std::string::npos) {
            cur.last_seen_closed_scan = extractIntAfter(line, "\"last_seen_closed_scan\":");
        } else if (in_item && line.find("\"updated_at\"") != std::string::npos) {
            cur.updated_at = extractIntAfter(line, "\"updated_at\":");
        }
    }
    if (in_item && !cur.category.empty()) {
        items_.push_back(cur);
    }
    return true;
}

bool InventoryStore::save() const {
    if (path_.empty()) {
        return false;
    }
    const auto slash = path_.find_last_of('/');
    if (slash != std::string::npos) {
        std::string dir;
        for (size_t i = 0; i < slash; ++i) {
            if (path_[i] == '/' && !dir.empty()) {
                mkdir(dir.c_str(), 0755);
            }
            dir.push_back(path_[i]);
        }
        if (!dir.empty()) {
            mkdir(dir.c_str(), 0755);
        }
    }
    std::ofstream out(path_);
    if (!out) {
        return false;
    }
    out << "{\n  \"items\": [\n";
    for (size_t i = 0; i < items_.size(); ++i) {
        const auto& it = items_[i];
        out << "    {\"class\":\"" << it.category << "\",\"category\":\"" << it.category
            << "\",\"name\":\"" << it.name << "\",\"quantity\":" << it.quantity
            << ",\"confidence\":" << it.confidence << ",\"missing_streak\":" << it.missing_streak
            << ",\"last_seen_closed_scan\":" << it.last_seen_closed_scan
            << ",\"updated_at\":" << it.updated_at << ",\"source\":\"vision_confirmed\"}";
        if (i + 1 < items_.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << "  ],\n  \"pending_review_count\":" << pending_review_.size()
        << ",\n  \"pending_action_count\":" << pending_actions_.size() << "\n}\n";
    return true;
}

void InventoryStore::touchItem(const std::string& category, int delta, int64_t timestamp_ms,
                               std::vector<ItemCountDelta>& inventory_delta_out,
                               float confidence_after, const char* source) {
    (void)source;
    if (category.empty() || delta == 0) {
        return;
    }
    if (InventoryItem* it = findItem(category)) {
        const int old_q = it->quantity;
        it->quantity = std::max(0, it->quantity + delta);
        it->updated_at = timestamp_ms;
        it->confidence = std::min(1.f, std::max(cfg_.inventory_confidence_floor, confidence_after));
        it->missing_streak = 0;
        it->last_seen_closed_scan = timestamp_ms;
        const int applied = it->quantity - old_q;
        if (applied != 0) {
            inventory_delta_out.push_back({category, applied});
        }
        return;
    }
    if (delta > 0) {
        InventoryItem ni;
        ni.category = category;
        ni.name = category;
        ni.quantity = delta;
        ni.updated_at = timestamp_ms;
        ni.confidence = std::min(1.f, std::max(cfg_.inventory_confidence_floor, confidence_after));
        ni.missing_streak = 0;
        ni.last_seen_closed_scan = timestamp_ms;
        items_.push_back(ni);
        inventory_delta_out.push_back({category, delta});
    }
}

void InventoryStore::pushRecentConfirmed(const ConfirmedInfo& confirmed, int64_t timestamp_ms,
                                         int session_id) {
    ConfirmedEventSummary s;
    s.type = confirmed.type;
    s.class_name = confirmed.class_name;
    s.quantity = confirmed.quantity;
    s.confidence = confirmed.confidence;
    s.timestamp_ms = timestamp_ms;
    s.session_id = session_id;
    const auto now = std::chrono::system_clock::now();
    s.wall_ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       now.time_since_epoch())
                       .count();
    recent_confirmed_.push_back(s);
    while (recent_confirmed_.size() > kMaxRecentConfirmed) {
        recent_confirmed_.erase(recent_confirmed_.begin());
    }
}

bool InventoryStore::tryApplyConfirmed(const ConfirmedInfo& confirmed, int64_t timestamp_ms,
                                       int session_id,
                                       std::vector<ItemCountDelta>& inventory_delta_out) {
    if (confirmed.type == FridgeEventType::TakeOutConfirmed) {
        const std::string cls = sanitizeItemClass(confirmed.class_name);
        const InventoryItem* it = findItem(cls);
        const int cur = it ? it->quantity : 0;
        if (cur < confirmed.quantity) {
            std::cout << "[inventory] reject take_out would go negative cls=" << cls
                      << " have=" << cur << " need=" << confirmed.quantity << "\n";
            return false;
        }
    }
    applyConfirmed(confirmed, timestamp_ms, session_id, inventory_delta_out);
    return true;
}

void InventoryStore::applyConfirmed(const ConfirmedInfo& confirmed, int64_t timestamp_ms,
                                    int session_id,
                                    std::vector<ItemCountDelta>& inventory_delta_out) {
    inventory_delta_out.clear();
    switch (confirmed.type) {
        case FridgeEventType::PutInConfirmed:
            touchItem(confirmed.class_name, confirmed.quantity, timestamp_ms, inventory_delta_out,
                      std::max(0.82f, confirmed.confidence), "vision_confirmed");
            pushRecentConfirmed(confirmed, timestamp_ms, session_id);
            break;
        case FridgeEventType::TakeOutConfirmed:
            touchItem(confirmed.class_name, -confirmed.quantity, timestamp_ms, inventory_delta_out,
                      std::max(0.85f, confirmed.confidence), "vision_confirmed");
            pushRecentConfirmed(confirmed, timestamp_ms, session_id);
            break;
        default:
            break;
    }
    save();
}

void InventoryStore::addNeedsReview(const InteractionRecord& record) {
    pending_review_.push_back(record);
    save();
}

void InventoryStore::dropPendingReview(int session_id, int64_t timestamp_ms) {
    const auto it = std::remove_if(
        pending_review_.begin(), pending_review_.end(),
        [session_id, timestamp_ms](const InteractionRecord& r) {
            if (r.session_id != session_id) {
                return false;
            }
            if (timestamp_ms > 0 && r.timestamp_ms != timestamp_ms) {
                return false;
            }
            return true;
        });
    if (it == pending_review_.end()) {
        return;
    }
    pending_review_.erase(it, pending_review_.end());
    save();
}

void InventoryStore::addPendingAction(int session_id, int64_t timestamp_ms,
                                      const ConfirmedInfo& pending) {
    ConfirmedInfo norm = pending;
    if (norm.type == FridgeEventType::PutInPending || norm.type == FridgeEventType::TakeOutPending) {
        norm.class_name = sanitizeItemClass(norm.class_name);
        if (norm.class_name == "unknown") {
            std::cout << "[inventory] skip pending without item class session=" << session_id
                      << "\n";
            return;
        }
    }
    PendingAction pa;
    pa.intent = norm.type;
    pa.class_name = norm.class_name;
    pa.quantity = std::max(1, norm.quantity);
    pa.session_id = session_id;
    pa.timestamp_ms = timestamp_ms;
    pending_actions_.push_back(std::move(pa));
    save();
    std::cout << "[inventory] pending " << fridgeEventTypeName(norm.type) << ":" << norm.class_name
              << " session=" << session_id << "\n";
}

void InventoryStore::confirmPendingFromClosedScanOnly(
    const std::vector<ItemDetection>& scan) {
    if (pending_actions_.empty()) return;
    const auto prev_counts = countItemsByClass(last_closed_baseline_);
    const auto observed = countItemsByClass(scan);

    std::vector<PendingAction> remaining;
    remaining.reserve(pending_actions_.size());
    for (const auto& p : pending_actions_) {
        const std::string& cls = p.class_name;
        const int pv = prev_counts.count(cls) ? prev_counts.at(cls) : 0;
        const int nv = observed.count(cls) ? observed.at(cls) : 0;
        ConfirmedInfo c;
        c.class_name = cls;
        c.confidence = 0.82f;
        bool confirmed = false;

        if (p.intent == FridgeEventType::PutInPending && nv > pv) {
            c.type = FridgeEventType::PutInConfirmed;
            c.quantity = std::max(1, nv - pv);
            confirmed = true;
        } else if (p.intent == FridgeEventType::TakeOutPending && nv < pv) {
            c.type = FridgeEventType::TakeOutConfirmed;
            c.quantity = std::max(1, pv - nv);
            confirmed = true;
        }

        if (confirmed) {
            std::vector<ItemCountDelta> d;
            applyConfirmed(c, 0, p.session_id, d);
            std::cout << "[inventory] closed_scan_light confirmed "
                      << fridgeEventTypeName(c.type) << ":" << cls << "\n";
        } else {
            remaining.push_back(p);
        }
    }
    pending_actions_ = std::move(remaining);
    save();
}

void InventoryStore::applyPositiveObservation(const std::string& cls, int observed_qty,
                                              int64_t timestamp_ms,
                                              std::vector<ItemCountDelta>& deltas) {
    InventoryItem* it = findItem(cls);
    if (!it) {
        return;
    }
    it->missing_streak = 0;
    it->last_seen_closed_scan = timestamp_ms;
    it->confidence =
        std::min(1.f, it->confidence + std::max(0.02f, cfg_.inventory_conf_seen_boost));
    if (observed_qty > it->quantity) {
        const int delta = observed_qty - it->quantity;
        it->quantity = observed_qty;
        it->updated_at = timestamp_ms;
        deltas.push_back({cls, delta});
    }
}

void InventoryStore::syncItemQuantity(const std::string& cls, int observed_qty,
                                      int64_t timestamp_ms,
                                      std::vector<ItemCountDelta>& deltas) {
    InventoryItem* it = findItem(cls);
    if (!it) {
        return;
    }
    observed_qty = std::max(0, observed_qty);
    if (observed_qty == it->quantity) {
        it->missing_streak = 0;
        if (observed_qty > 0) {
            it->last_seen_closed_scan = timestamp_ms;
            it->confidence =
                std::min(1.f, it->confidence + std::max(0.02f, cfg_.inventory_conf_seen_boost));
        }
        return;
    }
    const int delta = observed_qty - it->quantity;
    it->quantity = observed_qty;
    it->updated_at = timestamp_ms;
    it->missing_streak = 0;
    if (observed_qty > 0) {
        it->last_seen_closed_scan = timestamp_ms;
        it->confidence =
            std::min(1.f, it->confidence + std::max(0.02f, cfg_.inventory_conf_seen_boost));
    } else {
        it->confidence =
            std::max(cfg_.inventory_confidence_floor, it->confidence - cfg_.inventory_conf_miss_decay);
    }
    deltas.push_back({cls, delta});
    std::cout << "[inventory] sync_qty " << cls << " -> " << observed_qty << " (delta=" << delta
              << ")\n";
}

void InventoryStore::applyNegativeObservation(InventoryItem& it, bool session_had_hand,
                                              int64_t timestamp_ms,
                                              std::vector<ItemCountDelta>& deltas) {
    it.missing_streak += 1;
    it.confidence =
        std::max(cfg_.inventory_confidence_floor, it.confidence - cfg_.inventory_conf_miss_decay);

    const int clear_k = std::max(2, cfg_.inventory_missing_streak_clear);
    const bool block_delete =
        cfg_.inventory_no_hand_scan_no_delete && !session_had_hand;

    if (block_delete) {
        std::cout << "[inventory] miss " << it.category << " streak=" << it.missing_streak
                  << " (no-hand session, qty kept=" << it.quantity << ")\n";
        return;
    }

    if (it.missing_streak >= clear_k && it.quantity > 0) {
        const int removed = it.quantity;
        it.quantity = 0;
        it.updated_at = timestamp_ms;
        deltas.push_back({it.category, -removed});
        std::cout << "[inventory] cleared " << it.category << " after miss streak=" << clear_k
                  << "\n";
    }
}

void InventoryStore::confirmPendingFromObservation(const std::map<std::string, int>& prev_counts,
                                                   const std::map<std::string, int>& observed,
                                                   int64_t timestamp_ms,
                                                   ClosedBaselineResult& out) {
    std::vector<PendingAction> remaining;
    remaining.reserve(pending_actions_.size());
    for (const auto& p : pending_actions_) {
        const std::string& cls = p.class_name;
        const int pv = prev_counts.count(cls) ? prev_counts.at(cls) : 0;
        const int nv = observed.count(cls) ? observed.at(cls) : 0;
        ConfirmedInfo c;
        c.class_name = cls;
        c.confidence = 0.88f;
        bool confirmed = false;

        if (p.intent == FridgeEventType::PutInPending && nv > pv) {
            c.type = FridgeEventType::PutInConfirmed;
            c.quantity = std::max(1, nv - pv);
            confirmed = true;
        } else if (p.intent == FridgeEventType::TakeOutPending && nv < pv) {
            c.type = FridgeEventType::TakeOutConfirmed;
            c.quantity = std::max(1, pv - nv);
            confirmed = true;
        }

        if (confirmed) {
            out.confirmed_from_pending.push_back(c);
            std::vector<ItemCountDelta> d;
            applyConfirmed(c, timestamp_ms, p.session_id, d);
            out.observation_deltas.insert(out.observation_deltas.end(), d.begin(), d.end());
            std::cout << "[inventory] closed_scan confirmed "
                      << fridgeEventTypeName(c.type) << ":" << cls << "\n";
        } else {
            remaining.push_back(p);
        }
    }
    pending_actions_ = std::move(remaining);
    out.pending_remaining = static_cast<int>(pending_actions_.size());
}

ClosedBaselineResult InventoryStore::applyClosedObservation(
    const std::vector<ItemDetection>& scan, int64_t timestamp_ms, bool session_had_hand) {
    ClosedBaselineResult out;
    out.session_had_hand = session_had_hand;
    const auto prev_counts = countItemsByClass(last_closed_baseline_);
    const auto observed = countItemsByClass(scan);

    confirmPendingFromObservation(prev_counts, observed, timestamp_ms, out);

    std::vector<std::string> known;
    known.reserve(items_.size());
    for (const auto& it : items_) {
        known.push_back(it.category);
    }

    const bool sync_no_hand =
        cfg_.inventory_closed_scan_sync_qty && !session_had_hand;
    for (const auto& cls : known) {
        InventoryItem* it = findItem(cls);
        if (!it) {
            continue;
        }
        const int obs_qty = observed.count(cls) ? observed.at(cls) : 0;
        if (sync_no_hand) {
            syncItemQuantity(cls, obs_qty, timestamp_ms, out.observation_deltas);
        } else if (obs_qty > 0) {
            applyPositiveObservation(cls, obs_qty, timestamp_ms, out.observation_deltas);
        } else {
            applyNegativeObservation(*it, session_had_hand, timestamp_ms, out.observation_deltas);
        }
    }

    const int confirm_new_k = 2;
    for (const auto& [cls, cnt] : observed) {
        if (cnt <= 0 || findItem(cls)) {
            continue;
        }
        const bool allow_new = session_had_hand || hasPendingForClass(pending_actions_, cls,
                                                                    FridgeEventType::PutInPending);
        if (!allow_new) {
            new_class_seen_streak_[cls] += 1;
            if (new_class_seen_streak_[cls] >= confirm_new_k) {
                std::cout << "[inventory] new class " << cls
                          << " seen on " << confirm_new_k
                          << " closes without hand -> needs_review path (low conf add)\n";
                InventoryItem ni;
                ni.category = cls;
                ni.name = cls;
                ni.quantity = cnt;
                ni.confidence = cfg_.inventory_confidence_floor + 0.1f;
                ni.missing_streak = 0;
                ni.last_seen_closed_scan = timestamp_ms;
                ni.updated_at = timestamp_ms;
                items_.push_back(ni);
                out.observation_deltas.push_back({cls, cnt});
                new_class_seen_streak_.erase(cls);
            }
            continue;
        }
        InventoryItem ni;
        ni.category = cls;
        ni.name = cls;
        ni.quantity = cnt;
        ni.confidence = 0.72f;
        ni.missing_streak = 0;
        ni.last_seen_closed_scan = timestamp_ms;
        ni.updated_at = timestamp_ms;
        items_.push_back(ni);
        out.observation_deltas.push_back({cls, cnt});
        new_class_seen_streak_.erase(cls);
    }

    for (auto it = new_class_seen_streak_.begin(); it != new_class_seen_streak_.end();) {
        if (!observed.count(it->first)) {
            it = new_class_seen_streak_.erase(it);
        } else {
            ++it;
        }
    }

    items_.erase(std::remove_if(items_.begin(), items_.end(),
                                [](const InventoryItem& x) {
                                    return x.quantity <= 0 && x.confidence <= 0.3f;
                                }),
                 items_.end());

    updateVisualBaseline(scan);

    std::cout << "[inventory] closed_observation hand_session=" << (session_had_hand ? "yes" : "no")
              << " items=" << items_.size() << " deltas=" << out.observation_deltas.size()
              << "\n";
    return out;
}

void InventoryStore::updateVisualBaseline(const std::vector<ItemDetection>& scan) {
    last_closed_baseline_ = scan;
    save();
    std::cout << "[inventory] visual_baseline updated n=" << scan.size() << "\n";
}

std::vector<InventoryItem> InventoryStore::list() const { return items_; }

std::string InventoryStore::itemsJson() const {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < items_.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        const auto& it = items_[i];
        os << "{\"class\":\"" << it.category << "\",\"category\":\"" << it.category
           << "\",\"name\":\"" << it.name << "\",\"quantity\":" << it.quantity
           << ",\"confidence\":" << it.confidence << ",\"missing_streak\":" << it.missing_streak
           << ",\"last_seen_closed_scan\":" << it.last_seen_closed_scan
           << ",\"updated_at\":" << it.updated_at << ",\"source\":\"vision_confirmed\"}";
    }
    os << "]";
    return os.str();
}

std::string InventoryStore::recentConfirmedJson() const {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < recent_confirmed_.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        const auto& c = recent_confirmed_[i];
        os << "{\"type\":\"" << fridgeEventTypeName(c.type) << "\",\"class\":\""
           << c.class_name << "\",\"quantity\":" << c.quantity << ",\"confidence\":"
           << c.confidence << ",\"ts\":" << c.timestamp_ms << ",\"wall_ts\":" << c.wall_ts_ms
           << ",\"session_id\":" << c.session_id << "}";
    }
    os << "]";
    return os.str();
}

}  // namespace fridge
