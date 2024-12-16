#include "fridge/application/gesture_app.hpp"
#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

#include <fstream>
#include <iostream>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace {

bool parseIntArg(const std::string& s, int& out) {
    try {
        size_t n = 0;
        const int v = std::stoi(s, &n);
        if (n != s.size()) {
            return false;
        }
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--config path] [--model path] [--video path]\n"
              << "       [--camera index] [--device /dev/video-camera0]\n"
              << "       [--preview] [--no-display]\n"
              << "       [--stream] [--stream-host IP] [--stream-port N]\n"
              << "  Local: ./tools/fridge_hand_fridge.sh  (window hand_fridge)\n"
              << "  Stream: ./tools/fridge_stream.sh --no-display\n"
              << "  Logs: events-only by default; add --verbose for [post]/infer logs\n";
}

cv::Mat makeDisplayFrame(const cv::Mat& vis, int max_width) {
    if (vis.empty() || max_width <= 0 || vis.cols <= max_width) {
        return vis;
    }
    const double scale = static_cast<double>(max_width) / static_cast<double>(vis.cols);
    cv::Mat out;
    cv::resize(vis, out, cv::Size(), scale, scale, cv::INTER_AREA);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    fridge::AppConfig cfg;
    std::string config_path = "config/default.json";
    bool cli_stream = false;
    bool cli_no_display = false;
    std::string cli_model;
    std::string cli_video;
    std::string cli_device;
    int cli_camera = -1;
    std::string cli_stream_host;
    int cli_stream_port = -1;
    bool cli_preview = false;
    bool cli_verbose = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            cli_model = argv[++i];
        } else if (arg == "--video" && i + 1 < argc) {
            cli_video = argv[++i];
        } else if (arg == "--camera" && i + 1 < argc) {
            if (!parseIntArg(argv[++i], cli_camera)) {
                std::cerr << "[error] invalid --camera\n";
                return 1;
            }
        } else if (arg == "--device" && i + 1 < argc) {
            cli_device = argv[++i];
        } else if (arg == "--preview") {
            cli_preview = true;
        } else if (arg == "--no-display") {
            cli_no_display = true;
        } else if (arg == "--stream") {
            cli_stream = true;
        } else if (arg == "--stream-host" && i + 1 < argc) {
            cli_stream_host = argv[++i];
        } else if (arg == "--stream-port" && i + 1 < argc) {
            if (!parseIntArg(argv[++i], cli_stream_port)) {
                std::cerr << "[error] invalid --stream-port\n";
                return 1;
            }
        } else if (arg == "--verbose") {
            cli_verbose = true;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else {
            printUsage(argv[0]);
            return 1;
        }
    }

    if (!fridge::loadConfig(config_path, cfg)) {
        std::cerr << "[warn] config not loaded: " << config_path << ", using defaults\n";
    } else {
        fridge::logLoadedConfig(config_path, cfg);
    }
    if (!cli_model.empty()) cfg.model_path = cli_model;
    if (!cli_video.empty()) cfg.video_path = cli_video;
    if (!cli_device.empty()) cfg.camera_device = cli_device;
    if (cli_camera >= 0) {
        cfg.camera_index = cli_camera;
        cfg.camera_id = cli_camera;
    }
    if (!cli_stream_host.empty()) cfg.stream_host = cli_stream_host;
    if (cli_stream_port > 0) cfg.stream_port = cli_stream_port;
    if (cli_preview) cfg.infer_enabled = false;
    if (cli_stream) {
        cfg.stream_enabled = true;
    }
    if (cli_no_display) {
        cfg.show_window = false;
    }
    if (!cli_verbose) {
        cfg.log_quiet = true;
        cfg.post_log_verbose = false;
        cfg.infer_submit_log = false;
    }

    std::cerr << "[fridge_gesture] build=fridge-gesture-events-log-v6"
              << " log=" << (cfg.log_quiet && !cfg.post_log_verbose ? "events-only" : "verbose")
              << " config=" << config_path << "\n";

    fridge::GestureApp app(cfg);
    if (!app.init()) {
        std::cerr << "[error] init failed.";
        if (cfg.infer_enabled) {
            std::cerr << " RKNN model required: " << cfg.model_path;
        } else {
            std::cerr << " Check IMX415 device " << cfg.camera_device;
        }
        std::cerr << "\n";
        return 2;
    }

    std::ofstream event_jsonl;
    if (!cfg.event_jsonl_path.empty()) {
        event_jsonl.open(cfg.event_jsonl_path, std::ios::app);
        if (!event_jsonl) {
            std::cerr << "[warn] cannot open event_jsonl: " << cfg.event_jsonl_path << "\n";
        } else {
            std::cout << "[GestureApp] events -> " << cfg.event_jsonl_path << " (JSONL)\n";
        }
    }

    app.setEventCallback([&cfg, &event_jsonl](const fridge::FridgeEvent& e) {
        const bool events_only = cfg.log_quiet && !cfg.post_log_verbose;
        if (!events_only) {
            std::cout << "[event] " << fridge::fridgeEventTypeName(e.type) << " gesture="
                      << fridge::gestureTypeName(e.gesture) << " conf=" << e.confidence
                      << " track=" << e.track_id << " ts=" << e.timestamp_ms << std::endl;
        }
        if (event_jsonl) {
            const char* gesture =
                e.gesture != fridge::GestureType::None ? fridge::gestureTypeName(e.gesture)
                                                       : "";
            event_jsonl << "{\"ts\":" << e.timestamp_ms << ",\"type\":\""
                        << fridge::fridgeEventTypeName(e.type) << "\"";
            if (gesture[0] != '\0') {
                event_jsonl << ",\"gesture\":\"" << gesture << "\"";
            }
            event_jsonl << ",\"track_id\":" << e.track_id << ",\"conf\":" << e.confidence
                        << "}\n";
            event_jsonl.flush();
        }
    });

    if (cfg.show_window) {
        cv::namedWindow(cfg.window_title, cv::WINDOW_NORMAL);
    }

    cv::Mat vis;
    while (true) {
        if (!app.runOnce(vis)) {
            std::cerr << "[error] frame grab failed\n";
            break;
        }
        if (cfg.show_window && !vis.empty()) {
            const cv::Mat display = makeDisplayFrame(vis, cfg.display_max_width);
            cv::imshow(cfg.window_title, display);
        }
        const int key = cfg.show_window ? cv::waitKey(1) : 10;
        if (key == 27 || key == 'q') {
            break;
        }
    }

    app.shutdown();
    if (cfg.show_window) {
        cv::destroyAllWindows();
    }
    return 0;
}
