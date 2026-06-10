#include "fridge/perception/http_mjpeg_server.hpp"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "fridge/core/detect_quality.hpp"
#include "fridge/perception/jpeg_encode.hpp"

#include "fridge/core/thread_utils.hpp"

namespace fridge {
namespace {

bool sendAll(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string localLanIPv4() {
    struct ifaddrs* ifaddr = nullptr;
    if (getifaddrs(&ifaddr) != 0 || !ifaddr) {
        return "127.0.0.1";
    }
    std::string fallback;
    for (auto* ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) {
            continue;
        }
        const auto* sin = reinterpret_cast<sockaddr_in*>(ifa->ifa_addr);
        char buf[INET_ADDRSTRLEN] = {};
        if (!inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) {
            continue;
        }
        const std::string ip = buf;
        if (ip == "127.0.0.1") {
            continue;
        }
        if (ip.compare(0, 8, "192.168.") == 0 || ip.compare(0, 3, "10.") == 0) {
            freeifaddrs(ifaddr);
            return ip;
        }
        if (fallback.empty()) {
            fallback = ip;
        }
    }
    freeifaddrs(ifaddr);
    return fallback.empty() ? std::string("127.0.0.1") : fallback;
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            default:
                out += c;
                break;
        }
    }
    return out;
}

std::string requestPath(const char* req) {
    if (!req) {
        return "/";
    }
    const char* line_end = std::strstr(req, "\r\n");
    const std::string first(line_end ? req : req, line_end ? line_end - req : std::strlen(req));
    const auto sp = first.find(' ');
    if (sp == std::string::npos) {
        return "/";
    }
    const auto path_start = sp + 1;
    const auto path_end = first.find(' ', path_start);
    if (path_end == std::string::npos) {
        return first.substr(path_start);
    }
    return first.substr(path_start, path_end - path_start);
}

bool requestAcceptsHtml(const char* req) {
    if (!req) {
        return false;
    }
    for (const char* p = req; p && *p;) {
        const char* line_end = std::strstr(p, "\r\n");
        if (line_end == p) {
            break;
        }
        const std::string line(line_end ? p : req, line_end ? line_end - p : std::strlen(p));
        if (line.size() >= 7 &&
            (line.rfind("Accept:", 0) == 0 || line.rfind("accept:", 0) == 0)) {
            return line.find("text/html") != std::string::npos;
        }
        if (!line_end) {
            break;
        }
        p = line_end + 2;
    }
    return false;
}

void splitPathAndQuery(const std::string& in, std::string& path, std::string& query) {
    const auto q = in.find('?');
    if (q == std::string::npos) {
        path = in;
        query.clear();
        return;
    }
    path = in.substr(0, q);
    query = in.substr(q + 1);
}

std::string queryParam(const std::string& query, const std::string& key) {
    if (query.empty() || key.empty()) {
        return {};
    }
    const std::string needle = key + "=";
    size_t pos = 0;
    while (pos < query.size()) {
        const size_t amp = query.find('&', pos);
        const std::string pair = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        if (pair.rfind(needle, 0) == 0) {
            return pair.substr(needle.size());
        }
        if (amp == std::string::npos) {
            break;
        }
        pos = amp + 1;
    }
    return {};
}

bool requestIsPost(const char* req) {
    return req && std::strncmp(req, "POST ", 5) == 0;
}

bool sendHttpRedirect(int client, const std::string& location) {
    std::ostringstream resp;
    resp << "HTTP/1.1 302 Found\r\n"
         << "Location: " << location << "\r\n"
         << "Cache-Control: no-cache\r\n"
         << "Content-Length: 0\r\n"
         << "Connection: close\r\n\r\n";
    const std::string s = resp.str();
    return sendAll(client, s.c_str(), s.size());
}

}  // namespace

void HttpMjpegServer::setWebStatus(const HttpMjpegWebStatus& status) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    web_status_ = status;
}

std::string HttpMjpegServer::requestQualityPresetChange(const std::string& preset_id) {
    if (!findDetectQualityPreset(preset_id)) {
        return "{\"ok\":false,\"error\":\"unknown_preset\"}";
    }
    {
        std::lock_guard<std::mutex> lock(quality_mutex_);
        pending_quality_preset_ = preset_id;
    }
    const DetectQualityPresetDef* p = findDetectQualityPreset(preset_id);
    std::ostringstream os;
    os << "{\"ok\":true,\"preset\":\"" << jsonEscape(preset_id) << "\""
       << ",\"detect_max_width\":" << p->detect_max_width
       << ",\"item_detect_max_width\":" << p->item_detect_max_width
       << ",\"label\":\"" << jsonEscape(p->label) << "\"}";
    return os.str();
}

std::optional<std::string> HttpMjpegServer::consumePendingQualityPreset() {
    std::lock_guard<std::mutex> lock(quality_mutex_);
    if (!pending_quality_preset_) {
        return std::nullopt;
    }
    std::string out = *pending_quality_preset_;
    pending_quality_preset_.reset();
    return out;
}

std::string HttpMjpegServer::requestReviewAction(int entry_id, const std::string& action) {
    if (entry_id < 0 || action.empty()) {
        return "{\"ok\":false,\"error\":\"bad_request\"}";
    }
    if (action != "confirm" && action != "reject" && action != "put_in" &&
        action != "take_out" && action != "put" && action != "take") {
        return "{\"ok\":false,\"error\":\"unknown_action\"}";
    }
    PendingReviewAction req;
    req.entry_id = entry_id;
    req.action = action;
    {
        std::lock_guard<std::mutex> lock(review_mutex_);
        pending_review_action_ = req;
    }
    std::ostringstream os;
    os << "{\"ok\":true,\"id\":" << entry_id << ",\"action\":\"" << jsonEscape(action) << "\"}";
    return os.str();
}

std::optional<HttpMjpegServer::PendingReviewAction>
HttpMjpegServer::consumePendingReviewAction() {
    std::lock_guard<std::mutex> lock(review_mutex_);
    if (!pending_review_action_) {
        return std::nullopt;
    }
    PendingReviewAction out = *pending_review_action_;
    pending_review_action_.reset();
    return out;
}

void HttpMjpegServer::pushEventJson(const std::string& json_object) {
    if (json_object.empty()) {
        return;
    }
    const auto now = std::chrono::system_clock::now();
    const int64_t wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                now.time_since_epoch())
                                .count();
    std::string stored = json_object;
    if (stored.find("\"wall_ts\"") == std::string::npos && !stored.empty() &&
        stored.back() == '}') {
        stored.pop_back();
        stored += ",\"wall_ts\":" + std::to_string(wall_ms) + "}";
    }
    std::lock_guard<std::mutex> lock(events_mutex_);
    event_log_.push_back(std::move(stored));
    while (event_log_.size() > kMaxEventLog) {
        event_log_.pop_front();
    }
}

std::string HttpMjpegServer::statusJson() const {
    HttpMjpegWebStatus s;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        s = web_status_;
    }
    std::ostringstream os;
    os << "{\"fsm\":\"" << jsonEscape(s.fsm) << "\""
       << ",\"door\":\"" << jsonEscape(s.door) << "\""
       << ",\"infer_paused\":" << (s.infer_paused ? "true" : "false")
       << ",\"hand_infer_active\":" << (s.hand_infer_active ? "true" : "false")
       << ",\"item_infer_active\":" << (s.item_infer_active ? "true" : "false")
       << ",\"item_count\":" << s.item_count << ",\"item_max_score\":" << s.item_max_score
       << ",\"item_infer_count\":" << s.item_infer_count
       << ",\"item_ready\":" << (s.item_ready ? "true" : "false")
       << ",\"session_phase\":\""
       << jsonEscape(s.session_phase) << "\""
       << ",\"last_event\":\"" << jsonEscape(s.last_event) << "\""
       << ",\"gesture\":\"" << jsonEscape(s.gesture) << "\""
       << ",\"track_count\":" << s.track_count << ",\"dwell_frames\":" << s.dwell_frames
       << ",\"motion\":" << s.motion_score << ",\"pending_review\":" << s.pending_review
       << ",\"review_queue_count\":" << s.review_queue_count
       << ",\"detect_quality_preset\":\"" << jsonEscape(s.detect_quality_preset) << "\""
       << ",\"detect_max_width\":" << s.detect_max_width
       << ",\"item_detect_max_width\":" << s.item_detect_max_width
       << ",\"inventory\":" << (s.inventory_json.empty() ? "[]" : s.inventory_json)
       << ",\"recent_confirmed\":"
       << (s.recent_confirmed_json.empty() ? "[]" : s.recent_confirmed_json)
       << ",\"review_queue\":"
       << (s.review_queue_json.empty() ? "[]" : s.review_queue_json) << "}";
    return os.str();
}

std::string HttpMjpegServer::qualityApiJson() const {
    HttpMjpegWebStatus s;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        s = web_status_;
    }
    std::ostringstream os;
    os << "{\"current\":\"" << jsonEscape(s.detect_quality_preset) << "\""
       << ",\"detect_max_width\":" << s.detect_max_width
       << ",\"item_detect_max_width\":" << s.item_detect_max_width << ",\"presets\":[";
    bool first = true;
    for (const auto& p : detectQualityPresets()) {
        if (!first) {
            os << ',';
        }
        first = false;
        os << "{\"id\":\"" << jsonEscape(p.id) << "\",\"label\":\"" << jsonEscape(p.label)
           << "\",\"detect_max_width\":" << p.detect_max_width
           << ",\"item_detect_max_width\":" << p.item_detect_max_width << "}";
    }
    os << "]}";
    return os.str();
}

std::string HttpMjpegServer::eventsJson() const {
    std::lock_guard<std::mutex> lock(events_mutex_);
    std::ostringstream os;
    os << "[";
    bool first = true;
    for (const auto& e : event_log_) {
        if (!first) {
            os << ",";
        }
        first = false;
        os << e;
    }
    os << "]";
    return os.str();
}

bool HttpMjpegServer::sendHttpResponse(int client, int code, const char* content_type,
                                      const std::string& body, bool keep_alive) {
    const char* status = (code == 200) ? "OK" : "Not Found";
    std::ostringstream resp;
    resp << "HTTP/1.1 " << code << " " << status << "\r\n"
         << "Content-Type: " << content_type << "\r\n"
         << "Cache-Control: no-cache\r\n"
         << "Access-Control-Allow-Origin: *\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
         << body;
    const std::string s = resp.str();
    return sendAll(client, s.c_str(), s.size());
}

std::string HttpMjpegServer::buildIndexHtml(int port) {
    (void)port;
    return R"(<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>冰箱手势监控</title>
<style>
:root{
  --bg:#0f1419;--panel:#1a2332;--border:#2d3a4f;
  --text:#e7ecf3;--muted:#8b9cb3;--accent:#3d9cf5;
  --ok:#34d399;--warn:#fbbf24;--err:#f87171;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  background:var(--bg);color:var(--text);min-height:100vh;display:flex;flex-direction:column}
header{display:flex;align-items:center;justify-content:space-between;
  padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);gap:12px;flex-wrap:wrap}
header h1{font-size:1rem;font-weight:600;letter-spacing:.02em}
.header-meta{display:flex;align-items:center;gap:10px;font-size:.85rem;color:var(--muted)}
.dot{width:10px;height:10px;border-radius:50%;background:var(--warn);flex-shrink:0}
.dot.live{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.dot.err{background:var(--err)}
.dot.err{background:var(--err)}
main{flex:1;display:grid;grid-template-columns:1fr min(280px,28vw);gap:0;align-items:start}
@media(max-width:900px){main{grid-template-columns:1fr;grid-template-rows:auto auto}}
.video-wrap{position:relative;background:#000;display:flex;align-items:center;justify-content:center;
  justify-self:center;margin:14px auto;overflow:hidden;border-radius:8px;
  max-width:min(820px,72vw);max-height:min(62vh,calc(100vh - 88px));width:fit-content;height:fit-content}
@media(max-width:900px){.video-wrap{max-width:96vw;max-height:50vh;margin:10px auto}}
#stream{display:block;width:auto;height:auto;max-width:min(820px,72vw);
  max-height:min(62vh,calc(100vh - 88px));object-fit:contain}
@media(max-width:900px){#stream{max-width:96vw;max-height:50vh}}
.video-placeholder{position:absolute;inset:0;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:8px;color:var(--muted);pointer-events:none}
.video-placeholder.hidden{display:none}
aside{background:var(--panel);border-left:1px solid var(--border);display:flex;flex-direction:column;
  max-height:calc(100vh - 52px);overflow-y:auto;overflow-x:hidden}
@media(max-width:900px){aside{border-left:none;border-top:1px solid var(--border);max-height:42vh}}
.panel{padding:12px 14px;border-bottom:1px solid var(--border)}
.panel h2{font-size:.75rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:10px}
.status-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.stat{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:8px 10px}
.stat label{display:block;font-size:.7rem;color:var(--muted);margin-bottom:2px}
.stat span{font-size:.95rem;font-weight:600;word-break:break-all}
.stat.wide{grid-column:1/-1}
.fsm-inside span{color:var(--ok)}
.fsm-idle span{color:var(--muted)}
.events{flex:1;overflow-y:auto;padding:8px 10px;font-size:.82rem;line-height:1.45}
.event-item{padding:8px 10px;margin-bottom:6px;background:var(--bg);border-radius:8px;
  border-left:3px solid var(--border)}
.event-item.enter{border-left-color:var(--ok)}
.event-item.leave{border-left-color:var(--accent)}
.event-item.gesture{border-left-color:var(--warn)}
.event-item .ts{color:var(--muted);font-size:.72rem}
.event-item .tag{font-weight:600;margin-right:6px}
.inventory-list{max-height:180px;overflow-y:auto;font-size:.82rem}
.inv-row{padding:6px 8px;margin-bottom:4px;background:var(--bg);border:1px solid var(--border);border-radius:6px}
.inv-row.warn{border-color:var(--warn)}
.inv-row.low-conf .inv-meta{color:var(--warn)}
.inv-top{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.inv-row .name{font-weight:600;flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.inv-row .qty{color:var(--accent);font-weight:700;flex-shrink:0}
.inv-meta{font-size:.7rem;color:var(--muted);margin-top:3px;display:flex;flex-wrap:wrap;gap:6px 10px}
.inv-meta .miss{color:var(--warn);font-weight:600}
.inv-empty{color:var(--muted);padding:8px;font-size:.82rem}
.inv-hint{font-size:.72rem;color:var(--muted);margin-top:6px}
.review-list{max-height:200px;overflow-y:auto;font-size:.82rem}
.review-row{padding:8px;margin-bottom:6px;background:var(--bg);border:1px solid var(--border);
  border-radius:8px;border-left:3px solid var(--warn)}
.review-top{display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.review-row .cls{font-weight:600;flex:1;min-width:0}
.review-row .meta{font-size:.7rem;color:var(--muted);margin-top:4px}
.review-btns{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.review-btns button{padding:4px 8px;font-size:.72rem}
.review-btns button.confirm{border-color:var(--ok);color:var(--ok)}
.review-btns button.reject{border-color:var(--err);color:var(--err)}
.review-bar{position:fixed;z-index:200;right:0;bottom:0;width:min(280px,28vw);
  background:var(--panel);border-top:2px solid var(--warn);border-left:1px solid var(--border);
  padding:12px 14px;box-shadow:0 -6px 24px rgba(0,0,0,.45)}
.review-bar.hidden{display:none}
.review-bar-head{font-size:.85rem;font-weight:700;color:var(--warn);margin-bottom:4px}
.review-bar-meta{font-size:.72rem;color:var(--muted);margin-bottom:10px;line-height:1.4}
@media(max-width:900px){.review-bar{left:0;width:100%;border-left:none}}
.stat.clickable{cursor:pointer}
.stat.clickable:hover{border-color:var(--warn)}
.toolbar{display:flex;gap:8px;flex-wrap:wrap}
button{background:var(--bg);color:var(--text);border:1px solid var(--border);
  border-radius:6px;padding:6px 12px;font-size:.82rem;cursor:pointer}
button:hover{border-color:var(--accent);color:var(--accent)}
button.quality-active{border-color:var(--ok);color:var(--ok);font-weight:600}
footer{padding:4px 14px;font-size:.7rem;color:var(--muted);border-top:1px solid var(--border);flex-shrink:0}
body.sidebar-hidden main{grid-template-columns:1fr 0}
body.sidebar-hidden aside{display:none}
</style>
</head>
<body>
<header>
  <h1>冰箱手势 · 实时画面</h1>
  <div class="header-meta">
    <span class="dot" id="connDot" title="视频流"></span>
    <span id="connText">连接中…</span>
    <span id="hostLabel"></span>
    <div class="toolbar">
      <button type="button" id="btnFs">全屏</button>
      <button type="button" id="btnWide">隐藏侧栏</button>
      <button type="button" id="btnReload">刷新画面</button>
    </div>
  </div>
</header>
<main>
  <div class="video-wrap" id="videoWrap">
    <div class="video-placeholder" id="placeholder">
      <span>等待视频流…</span>
      <small>请确认程序已启动且相机正常</small>
    </div>
    <img id="stream" src="/stream" alt="live">
  </div>
  <aside>
    <div class="panel">
      <h2>运行状态</h2>
      <div class="status-grid">
        <div class="stat" id="statDoor"><label>门磁</label><span>—</span></div>
        <div class="stat" id="statFsm"><label>模式</label><span>—</span></div>
        <div class="stat" id="statItems"><label>物品</label><span>—</span></div>
        <div class="stat" id="statPhase"><label>阶段</label><span>—</span></div>
        <div class="stat"><label>跟踪</label><span id="statTracks">0</span></div>
        <div class="stat"><label>停留帧</label><span id="statDwell">0</span></div>
        <div class="stat"><label>运动</label><span id="statMotion">0</span></div>
        <div class="stat" id="statReview"><label>待确认</label><span>0</span></div>
        <div class="stat wide" id="statConfirmed"><label>最近确认</label><span>—</span></div>
        <div class="stat wide"><label>最近事件</label><span id="statEvent">—</span></div>
      </div>
    </div>
    <div class="panel">
      <h2>待确认 · 人工复核</h2>
      <p class="inv-hint" style="margin:-4px 0 8px">点击下方按钮确认后才会写入库存</p>
      <div class="review-list" id="reviewList"><div class="inv-empty">暂无待确认</div></div>
    </div>
    <div class="panel">
      <h2>检测画质</h2>
      <div class="toolbar" id="qualityBtns"></div>
      <p class="inv-hint" id="qualityHint">加载中…</p>
    </div>
    <div class="panel">
      <h2>冰箱库存</h2>
      <p class="inv-hint" style="margin:-4px 0 8px">置信度 · 关门连续未见到次数</p>
      <div class="inventory-list" id="inventoryList"><div class="inv-empty">加载中…</div></div>
      <div class="inv-hint" id="inventoryHint"></div>
    </div>
    <div class="panel" style="flex:1;display:flex;flex-direction:column;min-height:0;border-bottom:none">
      <h2>事件记录</h2>
      <div class="events" id="eventLog"><div class="event-item"><span class="ts">等待事件…</span></div></div>
    </div>
  </aside>
</main>
<div id="reviewBar" class="review-bar hidden">
  <div class="review-bar-head">⚠ 待确认 · 请操作</div>
  <div class="review-bar-meta" id="reviewBarMeta">—</div>
  <div class="review-btns" id="reviewBarBtns"></div>
</div>
<footer>UI review-v3 · 视频 <code>/stream</code> · 请强制刷新 Ctrl+F5</footer>
<script>
(function(){
  const stream=document.getElementById('stream');
  const dot=document.getElementById('connDot');
  const connText=document.getElementById('connText');
  const placeholder=document.getElementById('placeholder');
  const hostLabel=document.getElementById('hostLabel');
  hostLabel.textContent=location.host;

  const labels={
    hand_enter:'手进入 ROI',hand_leave:'手离开 ROI',
    door_open:'门开',door_closed:'门关',
    session_start:'会话开始',session_end:'会话结束',
    put_in_candidate:'放入',take_out_candidate:'取出',
    organize_candidate:'整理',hand_interference:'干扰',
    put_in_confirmed:'放入确认',take_out_confirmed:'取出确认',
    put_in_pending:'放入待关门确认',take_out_pending:'取出待关门确认',
    organize_confirmed:'整理确认',needs_review:'待复核',
    baseline_initialized:'基线建立',no_change:'无变化',scan_empty:'扫描为空',
    scan_uncertain:'扫描不确定',
    manual_confirmed:'人工确认',manual_corrected:'人工修正',manual_rejected:'人工驳回',
    before_baseline_invalid:'before 基线无效',
    before_baseline_unstable:'before 基线不稳定',after_baseline_unstable:'after 基线不稳定',
    baseline_not_inventory_safe:'基线未达库存安全',baseline_unstable:'基线不稳定',
    closed_monitor_sync:'关门监视同步',inventory_sync:'库存同步',
    put_in:'放入',take_out:'取出',organize:'整理',pass_through:'穿过'
  };
  const fsmLabels={idle:'空闲',inside:'手在区内',left:'刚离开',item_scan:'物品识别中'};
  const phaseLabels={boot_idle:'启动待机',first_interaction:'首次交互',item_scan:'关门扫物',operational:'正常运行'};
  const doorLabels={open:'开',closed:'关',unavailable:'不可用',unknown:'未知'};

  function setConn(live,msg){
    dot.className='dot'+(live?' live':(msg?' err':''));
    connText.textContent=msg||(live?'直播中':'连接中…');
  }

  stream.onload=function(){
    placeholder.classList.add('hidden');
    setConn(true,'直播中');
  };
  stream.onerror=function(){
    placeholder.classList.remove('hidden');
    setConn(false,'流中断');
    setTimeout(reloadStream,1500);
  };

  function reloadStream(){
    stream.src='/stream?t='+Date.now();
  }
  document.getElementById('btnReload').onclick=reloadStream;

  document.getElementById('btnFs').onclick=function(){
    const el=document.getElementById('videoWrap');
    if(el.requestFullscreen) el.requestFullscreen();
    else if(el.webkitRequestFullscreen) el.webkitRequestFullscreen();
  };

  const btnWide=document.getElementById('btnWide');
  btnWide.onclick=function(){
    document.body.classList.toggle('sidebar-hidden');
    btnWide.textContent=document.body.classList.contains('sidebar-hidden')?'显示侧栏':'隐藏侧栏';
  };

  function fmtTs(ms){
    if(!ms&&ms!==0) return '';
    if(ms>1e12) return new Date(ms).toLocaleString();
    const s=Math.floor(ms/1000);
    const h=Math.floor(s/3600), m=Math.floor((s%3600)/60), sec=s%60;
    const pad=function(n){return n<10?'0'+n:String(n);};
    return (h?h+':':'')+pad(m)+':'+pad(sec)+' (运行)';
  }

  function eventTs(e){
    return e.wall_ts||e.ts||0;
  }

  function fmtEvent(e){
    if(e.record_type==='manual_review'){
      const act=e.action||'manual_review';
      const applied=e.applied||{};
      const tag=labels[act]||act;
      let detail='';
      if(applied.class) detail+=' · '+applied.class;
      if(applied.quantity) detail+=' ×'+applied.quantity;
      return '<div class="event-item gesture"><span class="tag">'+tag+'</span>'+detail+
        '<div class="ts">'+fmtTs(eventTs(e))+'</div></div>';
    }
    const type=e.type||'';
    const g=e.gesture||'';
    if(type==='item_snapshot'){
      const items=e.items||[];
      const names=items.map(function(it){return (it.class||'?')+' '+Number(it.score||0).toFixed(2);}).join(', ');
      const tag=e.tag?(' · '+e.tag):'';
      return '<div class="event-item gesture"><span class="tag">物品识别'+tag+'</span>'
        +(items.length?(' ×'+items.length+' '+names):' (无)')
        +'<div class="ts">'+(e.ts?fmtTs(eventTs(e)):'')+'</div></div>';
    }
    let tag=labels[type]||type;
    if(g) tag+=(tag?' · ':'')+(labels[g]||g);
    let cls='event-item';
    if(type.indexOf('enter')>=0) cls+=' enter';
    else if(type.indexOf('leave')>=0) cls+=' leave';
    else if(g) cls+=' gesture';
    const ts=fmtTs(eventTs(e));
    const id=e.track_id!=null?' #'+e.track_id:'';
    const conf=e.conf!=null&&e.conf<1?' conf='+e.conf.toFixed(2):'';
    return '<div class="'+cls+'"><span class="tag">'+tag+'</span>'+id+conf+
      '<div class="ts">'+ts+'</div></div>';
  }

  function fmtInteraction(e){
    if(e.record_type==='manual_review') return fmtEvent(e);
    if(!e.confirmed_event&&!e.item_delta) return fmtEvent(e);
    const ce=e.confirmed_event||{};
    const tag=labels[ce.type]||ce.type||'interaction';
    const cls=e.item_delta&&e.item_delta.length?' gesture':' event-item';
    let detail='';
    if(ce.class) detail+=' · '+ce.class;
    if(ce.quantity) detail+=' ×'+ce.quantity;
    if(e.item_delta&&e.item_delta.length){
      detail+=' · Δ '+e.item_delta.map(function(d){return d.class+(d.delta>0?('+'+d.delta):d.delta);}).join(', ');
    }
    return '<div class="event-item gesture"><span class="tag">'+tag+'</span>'+detail+
      '<div class="ts">'+fmtTs(eventTs(e))+'</div></div>';
  }

  function escHtml(s){
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  }

  function renderInventory(list,pending){
    const el=document.getElementById('inventoryList');
    const hint=document.getElementById('inventoryHint');
    if(!list||!list.length){
      el.innerHTML='<div class="inv-empty">暂无库存记录</div>';
    }else{
      el.innerHTML=list.map(function(it){
        const name=escHtml(it.name||it.category||'?');
        const qty=it.quantity!=null?it.quantity:0;
        const conf=it.confidence!=null?Number(it.confidence):null;
        const streak=it.missing_streak!=null?Number(it.missing_streak):0;
        const confPct=conf!=null&&!isNaN(conf)?Math.round(conf*100):null;
        let rowCls='inv-row';
        if(streak>=2) rowCls+=' warn';
        else if(conf!=null&&conf<0.45) rowCls+=' low-conf';
        let meta='<div class="inv-meta">';
        if(confPct!=null) meta+='<span>置信 '+confPct+'%</span>';
        if(streak>0) meta+='<span class="miss">关门未见到 ×'+streak+'</span>';
        else if(confPct!=null) meta+='<span>关门已确认</span>';
        meta+='</div>';
        return '<div class="'+rowCls+'"><div class="inv-top"><span class="name">'+name+
          '</span><span class="qty">×'+qty+'</span></div>'+meta+'</div>';
      }).join('');
    }
    hint.textContent=pending>0?('待确认 '+pending+' 条（含 review_queue）'):'';
  }

  const reasonLabels={
    needs_review:'需复核',low_confidence_confirmed:'低置信确认',
    multi_item_delta:'多物品变化',empty_before_or_after:'快照为空',
    item_delta_without_candidate:'无手势有变化',inventory_negative:'库存将变负',
    class_conflict_take_vs_add:'取出/增加冲突',class_conflict_put_vs_remove:'放入/减少冲突',
    weak_items_only_evidence:'仅弱检测证据',low_item_detection_quality:'检测质量不足',
    baseline_not_inventory_safe:'基线未达库存安全',before_baseline_unstable:'before 基线不稳定',
    after_baseline_unstable:'after 基线不稳定',baseline_unstable:'基线不稳定'
  };

  let lastReviewJson='';
  let lastEventsJson='';

  function reviewBtnHtml(id){
    return '<button type="button" class="confirm" data-action="confirm" data-id="'+id+'">✓ 确认</button>'
      +'<button type="button" data-action="put_in" data-id="'+id+'">放入</button>'
      +'<button type="button" data-action="take_out" data-id="'+id+'">取出</button>'
      +'<button type="button" class="reject" data-action="reject" data-id="'+id+'">✗ 驳回</button>';
  }

  function wireReviewButtons(root){
    if(!root) return;
    root.querySelectorAll('button[data-action]').forEach(function(btn){
      btn.onclick=function(){
        submitReview(btn.getAttribute('data-id'),btn.getAttribute('data-action'));
      };
    });
  }

  function reviewRowHtml(r){
    const cls=escHtml(r.class||'?');
    const reason=reasonLabels[r.reason]||r.reason||'—';
    const ctype=labels[r.confirmed_type]||r.confirmed_type||'—';
    const delta=r.item_delta!=null&&r.item_delta!==0
      ?(r.item_delta>0?(' +'+r.item_delta):(' '+r.item_delta)):'';
    const qty=r.quantity!=null?r.quantity:1;
    return '<div class="review-row" data-id="'+r.id+'">'
      +'<div class="review-top"><span class="cls">'+cls+delta+'</span>'
      +'<span>×'+qty+'</span></div>'
      +'<div class="meta">'+escHtml(reason)+' · '+escHtml(ctype)
      +' · 会话 '+r.session_id+'</div>'
      +'<div class="review-btns">'+reviewBtnHtml(r.id)+'</div></div>';
  }

  function updateReviewUi(list){
    const el=document.getElementById('reviewList');
    const bar=document.getElementById('reviewBar');
    const barMeta=document.getElementById('reviewBarMeta');
    const barBtns=document.getElementById('reviewBarBtns');
    if(!list||!list.length){
      if(el) el.innerHTML='<div class="inv-empty">暂无待确认</div>';
      if(bar) bar.classList.add('hidden');
      return;
    }
    if(el){
      el.innerHTML=list.map(reviewRowHtml).join('');
      wireReviewButtons(el);
    }
    if(bar&&barMeta&&barBtns){
      bar.classList.remove('hidden');
      const r=list[0];
      const cls=r.class||'?';
      const delta=r.item_delta!=null&&r.item_delta!==0
        ?(r.item_delta>0?(' +'+r.item_delta):(' '+r.item_delta)):'';
      let meta=cls+delta+' · 会话 '+r.session_id;
      if(list.length>1) meta+=' · 还有 '+(list.length-1)+' 条（见上方列表）';
      barMeta.textContent=meta;
      barBtns.innerHTML=reviewBtnHtml(r.id);
      wireReviewButtons(barBtns);
    }
  }

  async function submitReview(id,action){
    if(id==null||!action) return;
    try{
      const r=await fetch('/api/review?id='+encodeURIComponent(id)
        +'&action='+encodeURIComponent(action),{method:'POST'});
      const j=await r.json();
      if(!j.ok) return;
      lastReviewJson='';
      pollStatus();
      pollEvents();
    }catch(e){}
  }

  function renderRecentConfirmed(list){
    const el=document.getElementById('statConfirmed');
    if(!el) return;
    if(!list||!list.length){ el.querySelector('span').textContent='—'; return; }
    const c=list[list.length-1];
    const tag=labels[c.type]||c.type||'—';
    let txt=tag;
    if(c.class) txt+=' · '+c.class;
    if(c.quantity) txt+=(c.type&&c.type.indexOf('take')>=0?' -':' +')+c.quantity;
    const ts=c.wall_ts||c.ts;
    if(ts) txt+=' · '+fmtTs(ts);
    el.querySelector('span').textContent=txt;
  }

  let lastInvJson='';
  let qualityPresets=[];
  let currentQuality='balanced';

  function updateQualityHint(q){
    const el=document.getElementById('qualityHint');
    const hand=q.detect_max_width||0;
    const item=q.item_detect_max_width||0;
    let label=currentQuality;
    for(let i=0;i<qualityPresets.length;++i){
      if(qualityPresets[i].id===currentQuality){ label=qualityPresets[i].label; break; }
    }
    el.textContent='当前 '+label+' · 手部缩放 '+hand+'px · 物品 '+item+'px';
  }

  function renderQualityBtns(){
    const el=document.getElementById('qualityBtns');
    if(!qualityPresets.length){ el.innerHTML=''; return; }
    el.innerHTML=qualityPresets.map(function(p){
      const active=p.id===currentQuality?' quality-active':'';
      return '<button type="button" class="'+active+'" data-preset="'+p.id+'">'+escHtml(p.label)+'</button>';
    }).join('');
    el.querySelectorAll('button[data-preset]').forEach(function(btn){
      btn.onclick=function(){ setQuality(btn.getAttribute('data-preset')); };
    });
  }

  async function loadQuality(){
    try{
      const r=await fetch('/api/quality');
      const q=await r.json();
      qualityPresets=q.presets||[];
      currentQuality=q.current||'balanced';
      renderQualityBtns();
      updateQualityHint(q);
    }catch(e){}
  }

  async function setQuality(id){
    if(!id||id===currentQuality) return;
    try{
      const r=await fetch('/api/quality?preset='+encodeURIComponent(id),{method:'POST'});
      const j=await r.json();
      if(!j.ok) return;
      currentQuality=j.preset||id;
      renderQualityBtns();
      updateQualityHint(j);
      reloadStream();
      pollStatus();
    }catch(e){}
  }

  async function pollStatus(){
    try{
      const r=await fetch('/api/status');
      const s=await r.json();
      const fsmEl=document.getElementById('statFsm');
      const doorClosed=s.door==='closed';
      const itemActive=!!s.item_infer_active;
      let modeText='—';
      if(itemActive) modeText='物品识别中';
      else if(s.hand_infer_active) modeText=fsmLabels[s.fsm]||s.fsm||'手势识别';
      else if(s.infer_paused) modeText='暂停';
      else modeText=fsmLabels[s.fsm]||s.fsm||'—';
      fsmEl.querySelector('span').textContent=modeText;
      fsmEl.className='stat'+(itemActive?' fsm-inside':(s.fsm==='inside'?' fsm-inside':' fsm-idle'));
      const doorEl=document.getElementById('statDoor');
      const doorName=doorLabels[s.door]||s.door||'—';
      let doorHint='';
      if(itemActive) doorHint=' · 物品识别';
      else if(s.hand_infer_active) doorHint=' · 手势识别';
      else if(s.infer_paused) doorHint=' · 待机';
      doorEl.querySelector('span').textContent=doorName+doorHint;
      doorEl.className='stat'+(s.door==='open'?' fsm-inside':(s.door==='closed'?'':' fsm-idle'));
      const itemEl=document.getElementById('statItems');
      if(itemActive){
        itemEl.querySelector('span').textContent=(s.item_count??0)+' 个 · max '+
          (s.item_max_score!=null?Number(s.item_max_score).toFixed(2):'0');
        itemEl.className='stat fsm-inside';
      }else if(s.item_ready){
        itemEl.querySelector('span').textContent='待机';
        itemEl.className='stat fsm-idle';
      }else{
        itemEl.querySelector('span').textContent='未加载';
        itemEl.className='stat fsm-idle';
      }
      const phaseEl=document.getElementById('statPhase');
      const phaseName=phaseLabels[s.session_phase]||s.session_phase||'—';
      phaseEl.querySelector('span').textContent=phaseName;
      phaseEl.className='stat'+(s.session_phase==='item_scan'?' fsm-inside':' fsm-idle');
      document.getElementById('statTracks').textContent=s.track_count??0;
      document.getElementById('statDwell').textContent=s.dwell_frames??0;
      document.getElementById('statMotion').textContent=
        (s.motion!=null?Number(s.motion).toFixed(3):'0');
      const evRaw=s.last_event||(s.gesture&&s.gesture!=='none'?s.gesture:'—');
      let evText=evRaw;
      if(typeof evRaw==='string'&&evRaw.indexOf('item_scan:')===0){
        evText='物品识别 ×'+evRaw.split(':')[1];
      }else{
        evText=labels[evRaw]||evRaw;
      }
      document.getElementById('statEvent').textContent=evText;
      const reviewEl=document.getElementById('statReview');
      if(reviewEl){
        const rq=s.review_queue_count||0;
        const pr=s.pending_review||0;
        const pending=Math.max(rq,pr);
        reviewEl.querySelector('span').textContent=String(pending);
        reviewEl.className='stat clickable'+(pending>0?' fsm-inside':'');
        reviewEl.title=pending>0?'点击滚动到待确认区域':'';
        reviewEl.onclick=pending>0?function(){
          const t=document.getElementById('reviewList');
          if(t) t.scrollIntoView({behavior:'smooth',block:'start'});
        }:null;
      }
      renderRecentConfirmed(s.recent_confirmed||[]);
      const inv=s.inventory||[];
      const rqList=s.review_queue||[];
      const rqKey=JSON.stringify(rqList)+':'+(s.review_queue_count||0);
      if(rqKey!==lastReviewJson){
        lastReviewJson=rqKey;
        updateReviewUi(rqList);
      }
      const invKey=JSON.stringify(inv)+':'+(s.pending_review||0)+':'+(s.recent_confirmed||[]).length;
      if(invKey!==lastInvJson){
        lastInvJson=invKey;
        renderInventory(inv,s.pending_review||0);
      }
      if(s.detect_quality_preset&&s.detect_quality_preset!==currentQuality){
        currentQuality=s.detect_quality_preset;
        renderQualityBtns();
      }
      if(s.detect_max_width!=null){
        updateQualityHint({detect_max_width:s.detect_max_width,item_detect_max_width:s.item_detect_max_width});
      }
    }catch(e){}
  }

  async function pollEvents(){
    try{
      const r=await fetch('/api/events');
      const list=await r.json();
      const j=JSON.stringify(list);
      if(j===lastEventsJson) return;
      lastEventsJson=j;
      const log=document.getElementById('eventLog');
      if(!list.length){
        log.innerHTML='<div class="event-item"><span class="ts">暂无事件</span></div>';
        return;
      }
      log.innerHTML=list.slice().reverse().map(function(e){
        return (e.confirmed_event||e.item_delta||e.record_type==='event_fusion')?fmtInteraction(e):fmtEvent(e);
      }).join('');
    }catch(e){}
  }

  loadQuality();
  pollStatus();pollEvents();
  setInterval(pollStatus,400);
  setInterval(pollEvents,600);
  fetch('/api/review_queue').then(function(r){return r.json();}).then(function(list){
    if(Array.isArray(list)&&list.length) updateReviewUi(list);
  }).catch(function(){});
})();
</script>
</body>
</html>)";
}

bool HttpMjpegServer::start(const std::string& bind_host, int port, int fps, int jpeg_quality) {
    if (running_) {
        return true;
    }
    bind_host_ = bind_host.empty() ? "127.0.0.1" : bind_host;
    port_ = port;
    fps_ = std::max(1, std::min(60, fps));
    jpeg_quality_ = std::max(30, std::min(95, jpeg_quality));
    running_ = true;
    encoder_thread_ = std::thread(&HttpMjpegServer::encodeLoop, this);
    thread_ = std::thread(&HttpMjpegServer::serveLoop, this);

    const std::string ip = (bind_host_ == "0.0.0.0") ? localLanIPv4() : bind_host_;
    std::cout << "[HttpMjpeg] browser: http://" << ip << ":" << port_ << "/  (含侧栏，勿直接开 /stream)\n";
    std::cout << "[HttpMjpeg] stream:  http://" << ip << ":" << port_ << "/stream  (仅视频)\n";
    return true;
}

void HttpMjpegServer::stop() {
    running_ = false;
    if (server_fd_ >= 0) {
        ::shutdown(server_fd_, SHUT_RDWR);
    }
    if (encoder_thread_.joinable()) {
        encoder_thread_.join();
    }
    if (thread_.joinable()) {
        thread_.join();
    }
    std::lock_guard<std::mutex> lock(clients_mutex_);
    for (auto& t : client_threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    client_threads_.clear();
}

void HttpMjpegServer::publishFrame(const cv::Mat& bgr) {
    if (!running_ || bgr.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(frame_mutex_);
    latest_bgr_ = bgr.clone();
}

void HttpMjpegServer::encodeLoop() {
    normalizeCurrentThreadScheduling();
    const auto period = std::chrono::microseconds(1000000 / fps_);
    while (running_) {
        const auto tick_start = std::chrono::steady_clock::now();

        cv::Mat frame;
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            if (!latest_bgr_.empty()) {
                frame = latest_bgr_;
            }
        }

        if (!frame.empty()) {
            std::vector<uchar> encoded;
            if (encodeJpegBgr(frame, encoded, jpeg_quality_)) {
                std::lock_guard<std::mutex> lock(jpeg_mutex_);
                jpeg_buf_ = std::move(encoded);
            }
        }

        const auto elapsed = std::chrono::steady_clock::now() - tick_start;
        const auto sleep_for = period - elapsed;
        if (sleep_for.count() > 0) {
            std::this_thread::sleep_for(sleep_for);
        }
    }
}

void HttpMjpegServer::serveLoop() {
    normalizeCurrentThreadScheduling();
    server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) {
        std::cerr << "[HttpMjpeg] socket failed\n";
        running_ = false;
        return;
    }

    int opt = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (bind_host_ == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_host_.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "[HttpMjpeg] invalid bind host: " << bind_host_ << "\n";
        ::close(server_fd_);
        server_fd_ = -1;
        running_ = false;
        return;
    }
    addr.sin_port = htons(static_cast<uint16_t>(port_));

    if (bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "[HttpMjpeg] bind failed port=" << port_ << "\n";
        ::close(server_fd_);
        server_fd_ = -1;
        running_ = false;
        return;
    }

    listen(server_fd_, 8);

    while (running_) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(server_fd_, &fds);
        timeval tv{0, 200000};
        if (select(server_fd_ + 1, &fds, nullptr, nullptr, &tv) <= 0) {
            continue;
        }

        const int client = accept(server_fd_, nullptr, nullptr);
        if (client < 0) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            client_threads_.emplace_back(&HttpMjpegServer::serveClient, this, client);
        }
    }

    ::close(server_fd_);
    server_fd_ = -1;
}

void HttpMjpegServer::serveClient(int client) {
    int flag = 1;
    setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
    timeval snd_timeout{1, 0};
    setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &snd_timeout, sizeof(snd_timeout));

    char req[1024] = {};
    const ssize_t rn = recv(client, req, sizeof(req) - 1, 0);
    if (rn > 0) {
        req[rn] = '\0';
    }

    const std::string path_raw = requestPath(req);
    std::string path;
    std::string query;
    splitPathAndQuery(path_raw, path, query);

    if (path == "/api/status") {
        sendHttpResponse(client, 200, "application/json; charset=utf-8", statusJson());
        ::close(client);
        return;
    }
    if (path == "/api/events") {
        sendHttpResponse(client, 200, "application/json; charset=utf-8", eventsJson());
        ::close(client);
        return;
    }
    if (path == "/api/quality") {
        if (requestIsPost(req)) {
            const std::string preset = queryParam(query, "preset");
            sendHttpResponse(client, 200, "application/json; charset=utf-8",
                             requestQualityPresetChange(preset));
        } else {
            sendHttpResponse(client, 200, "application/json; charset=utf-8", qualityApiJson());
        }
        ::close(client);
        return;
    }
    if (path == "/api/review") {
        if (!requestIsPost(req)) {
            sendHttpResponse(client, 405, "application/json; charset=utf-8",
                             "{\"ok\":false,\"error\":\"method_not_allowed\"}");
        } else {
            int entry_id = -1;
            try {
                entry_id = std::stoi(queryParam(query, "id"));
            } catch (...) {
                entry_id = -1;
            }
            const std::string action = queryParam(query, "action");
            sendHttpResponse(client, 200, "application/json; charset=utf-8",
                             requestReviewAction(entry_id, action));
        }
        ::close(client);
        return;
    }
    if (path == "/api/review_queue") {
        HttpMjpegWebStatus s;
        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            s = web_status_;
        }
        sendHttpResponse(client, 200, "application/json; charset=utf-8",
                         s.review_queue_json.empty() ? "[]" : s.review_queue_json);
        ::close(client);
        return;
    }

    const bool wants_stream = path == "/stream" || path == "/mjpeg";

    if (wants_stream && requestAcceptsHtml(req)) {
        sendHttpRedirect(client, "/");
        ::close(client);
        return;
    }

    if (!wants_stream) {
        const std::string body = buildIndexHtml(port_);
        const std::string header =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Content-Length: " +
            std::to_string(body.size()) + "\r\n\r\n";
        sendAll(client, header.c_str(), header.size());
        sendAll(client, body.c_str(), body.size());
        ::close(client);
        return;
    }

    const std::string header =
        "HTTP/1.1 200 OK\r\n"
        "Cache-Control: no-cache, no-store, must-revalidate\r\n"
        "Pragma: no-cache\r\n"
        "Connection: keep-alive\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";

    if (!sendAll(client, header.c_str(), header.size())) {
        ::close(client);
        return;
    }

    const int send_interval_us = 1000000 / fps_;
    std::vector<uchar> jpeg;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (jpeg.empty() && std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lock(jpeg_mutex_);
            jpeg = jpeg_buf_;
        }
        if (jpeg.empty()) {
            usleep(5000);
        }
    }
    if (jpeg.empty()) {
        std::cerr << "[HttpMjpeg] no JPEG yet — check camera and that program is running\n";
    }

    while (running_) {
        {
            std::lock_guard<std::mutex> lock(jpeg_mutex_);
            jpeg = jpeg_buf_;
        }
        if (jpeg.empty()) {
            usleep(10000);
            continue;
        }

        const std::string part_header =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
            std::to_string(jpeg.size()) + "\r\n\r\n";

        if (!sendAll(client, part_header.c_str(), part_header.size()) ||
            !sendAll(client, reinterpret_cast<const char*>(jpeg.data()), jpeg.size()) ||
            !sendAll(client, "\r\n", 2)) {
            break;
        }
        usleep(static_cast<useconds_t>(send_interval_us));
    }

    ::close(client);
}

}  // namespace fridge
