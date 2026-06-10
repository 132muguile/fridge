#include "fridge/runtime/rga_preprocess.hpp"

#include "fridge/runtime/preprocess_buffer_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>

#include <im2d.h>
#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

constexpr int kDefaultPadGray = 114;

std::atomic<int> g_rga_probe_state{0};  // 0=unknown, 1=ok, -1=fail

void assignNhwcBytes(std::vector<uint8_t>& out, const uint8_t* data, size_t nbytes) {
    if (out.size() != nbytes) {
        out.resize(nbytes);
    }
    std::memcpy(out.data(), data, nbytes);
}

bool probeRgaOnce() {
    int expected = 0;
    if (!g_rga_probe_state.compare_exchange_strong(expected, 0)) {
        return g_rga_probe_state.load() > 0;
    }
    std::vector<uint8_t> src(3 * 3 * 3, 0);
    std::vector<uint8_t> dst(3 * 3 * 3, 0);
    const rga_buffer_handle_t src_h =
        importbuffer_virtualaddr(src.data(), 3, 3, RK_FORMAT_BGR_888);
    const rga_buffer_handle_t dst_h =
        importbuffer_virtualaddr(dst.data(), 3, 3, RK_FORMAT_BGR_888);
    if (src_h == 0 || dst_h == 0) {
        if (src_h) {
            releasebuffer_handle(src_h);
        }
        if (dst_h) {
            releasebuffer_handle(dst_h);
        }
        g_rga_probe_state.store(-1);
        return false;
    }
    const rga_buffer_t src_buf = wrapbuffer_handle(src_h, 3, 3, RK_FORMAT_BGR_888);
    const rga_buffer_t dst_buf = wrapbuffer_handle(dst_h, 3, 3, RK_FORMAT_BGR_888);
    const IM_STATUS st = imresize(src_buf, dst_buf, 1.0, 1.0);
    releasebuffer_handle(src_h);
    releasebuffer_handle(dst_h);
    const bool ok = (st == IM_STATUS_SUCCESS);
    g_rga_probe_state.store(ok ? 1 : -1);
    if (!ok) {
        std::cerr << "[RgaPreprocess] probe failed: " << imStrError(st) << "\n";
    } else {
        std::cout << "[RgaPreprocess] hardware RGA available\n";
    }
    return ok;
}

bool bindContinuousBgr(const cv::Mat& src_bgr, cv::Mat& continuous, RgaSrcImport& src_import) {
    if (src_bgr.empty() || src_bgr.type() != CV_8UC3) {
        return false;
    }
    continuous = src_bgr;
    if (!continuous.isContinuous()) {
        continuous = continuous.clone();
    }
    return src_import.bind(continuous.data, continuous.cols, continuous.rows, RK_FORMAT_BGR_888);
}

bool rgaImprocessToBuffer(RgaSrcImport& src_import,
                          int src_w,
                          int src_h,
                          PreprocessRgaBuffer& dst,
                          int dst_w,
                          int dst_h,
                          const im_rect& srect,
                          const im_rect& drect) {
    if (!src_import.valid() || !dst.valid() || srect.width <= 0 || srect.height <= 0 ||
        drect.width <= 0 || drect.height <= 0) {
        return false;
    }

    const rga_buffer_t src_buf = src_import.wrap(src_w, src_h, RK_FORMAT_BGR_888);
    const rga_buffer_t dst_buf = dst.wrap();
    const IM_STATUS check = imcheck(src_buf, dst_buf, srect, drect, IM_SYNC);
    if (check != IM_STATUS_NOERROR) {
        return false;
    }

    rga_buffer_t pat{};
    im_rect prect{};
    const IM_STATUS st =
        improcess(src_buf, dst_buf, pat, srect, drect, prect, -1, nullptr, nullptr, IM_SYNC);
    return st == IM_STATUS_SUCCESS;
}

bool rgaCvtBgrToRgb(PreprocessRgaBuffer& bgr, PreprocessRgaBuffer& rgb) {
    if (!bgr.valid() || !rgb.valid() || bgr.width() != rgb.width() || bgr.height() != rgb.height()) {
        return false;
    }
    const IM_STATUS st =
        imcvtcolor(bgr.wrap(), rgb.wrap(), RK_FORMAT_BGR_888, RK_FORMAT_RGB_888);
    return st == IM_STATUS_SUCCESS;
}

bool rgaImprocessBgr(const cv::Mat& src_bgr,
                     cv::Mat& dst_bgr,
                     int dst_w,
                     int dst_h,
                     const im_rect& srect,
                     const im_rect& drect) {
    if (src_bgr.empty() || dst_w <= 0 || dst_h <= 0 || src_bgr.type() != CV_8UC3) {
        return false;
    }
    if (srect.width <= 0 || srect.height <= 0 || drect.width <= 0 || drect.height <= 0) {
        return false;
    }

    cv::Mat src = src_bgr;
    if (!src.isContinuous()) {
        src = src.clone();
    }
    dst_bgr.create(dst_h, dst_w, CV_8UC3);
    if (!dst_bgr.isContinuous()) {
        return false;
    }

    const rga_buffer_handle_t src_handle = importbuffer_virtualaddr(
        src.data, src.cols, src.rows, RK_FORMAT_BGR_888);
    const rga_buffer_handle_t dst_handle =
        importbuffer_virtualaddr(dst_bgr.data, dst_w, dst_h, RK_FORMAT_BGR_888);
    if (src_handle == 0 || dst_handle == 0) {
        if (src_handle) {
            releasebuffer_handle(src_handle);
        }
        if (dst_handle) {
            releasebuffer_handle(dst_handle);
        }
        return false;
    }

    const rga_buffer_t src_buf = wrapbuffer_handle(src_handle, src.cols, src.rows, RK_FORMAT_BGR_888);
    const rga_buffer_t dst_buf = wrapbuffer_handle(dst_handle, dst_w, dst_h, RK_FORMAT_BGR_888);
    const IM_STATUS check = imcheck(src_buf, dst_buf, srect, drect, IM_SYNC);
    if (check != IM_STATUS_NOERROR) {
        releasebuffer_handle(src_handle);
        releasebuffer_handle(dst_handle);
        return false;
    }

    rga_buffer_t pat{};
    im_rect prect{};
    const IM_STATUS st =
        improcess(src_buf, dst_buf, pat, srect, drect, prect, -1, nullptr, nullptr, IM_SYNC);
    releasebuffer_handle(src_handle);
    releasebuffer_handle(dst_handle);
    return st == IM_STATUS_SUCCESS;
}

bool rgaResizeBgr(const cv::Mat& src_bgr, cv::Mat& dst_bgr, int dst_w, int dst_h) {
    if (src_bgr.empty() || dst_w <= 0 || dst_h <= 0 || src_bgr.type() != CV_8UC3) {
        return false;
    }
    cv::Mat src = src_bgr;
    if (!src.isContinuous()) {
        src = src.clone();
    }
    dst_bgr.create(dst_h, dst_w, CV_8UC3);
    if (!dst_bgr.isContinuous()) {
        return false;
    }

    const rga_buffer_handle_t src_handle = importbuffer_virtualaddr(
        src.data, src.cols, src.rows, RK_FORMAT_BGR_888);
    const rga_buffer_handle_t dst_handle =
        importbuffer_virtualaddr(dst_bgr.data, dst_w, dst_h, RK_FORMAT_BGR_888);
    if (src_handle == 0 || dst_handle == 0) {
        if (src_handle) {
            releasebuffer_handle(src_handle);
        }
        if (dst_handle) {
            releasebuffer_handle(dst_handle);
        }
        return false;
    }

    const rga_buffer_t src_buf = wrapbuffer_handle(src_handle, src.cols, src.rows, RK_FORMAT_BGR_888);
    const rga_buffer_t dst_buf = wrapbuffer_handle(dst_handle, dst_w, dst_h, RK_FORMAT_BGR_888);
    const double fx = static_cast<double>(dst_w) / static_cast<double>(src.cols);
    const double fy = static_cast<double>(dst_h) / static_cast<double>(src.rows);
    const IM_STATUS st = imresize(src_buf, dst_buf, fx, fy);
    releasebuffer_handle(src_handle);
    releasebuffer_handle(dst_handle);
    return st == IM_STATUS_SUCCESS;
}

bool rgaLetterboxWithPool(const cv::Mat& bgr,
                          int dst_w,
                          int dst_h,
                          bool output_rgb,
                          int pad_gray,
                          std::vector<uint8_t>& out_nhwc,
                          LetterboxMeta& letterbox,
                          PreprocessLetterboxSlot& slot) {
    const float r = std::min(static_cast<float>(dst_w) / static_cast<float>(bgr.cols),
                             static_cast<float>(dst_h) / static_cast<float>(bgr.rows));
    const int new_w = std::max(1, static_cast<int>(std::round(bgr.cols * r)));
    const int new_h = std::max(1, static_cast<int>(std::round(bgr.rows * r)));
    const int pad_x = (dst_w - new_w) / 2;
    const int pad_y = (dst_h - new_h) / 2;

    letterbox = {};
    letterbox.enabled = true;
    letterbox.scale = r;
    letterbox.pad_x = pad_x;
    letterbox.pad_y = pad_y;
    letterbox.source_w = bgr.cols;
    letterbox.source_h = bgr.rows;

    cv::Mat continuous;
    RgaSrcImport src_import;
    if (!bindContinuousBgr(bgr, continuous, src_import)) {
        return false;
    }

    const uint8_t pad_byte = static_cast<uint8_t>(pad_gray);
    std::fill(slot.canvas_bgr.data(), slot.canvas_bgr.data() + slot.canvas_bgr.byteSize(), pad_byte);

    const im_rect srect{0, 0, continuous.cols, continuous.rows};
    const im_rect drect{pad_x, pad_y, new_w, new_h};
    if (!rgaImprocessToBuffer(src_import, continuous.cols, continuous.rows, slot.canvas_bgr, dst_w,
                              dst_h, srect, drect)) {
        cv::Mat canvas_mat(dst_h, dst_w, CV_8UC3, slot.canvas_bgr.data());
        cv::Mat resized;
        cv::resize(continuous, resized, cv::Size(new_w, new_h));
        resized.copyTo(canvas_mat(cv::Rect(pad_x, pad_y, new_w, new_h)));
    }

    const size_t nbytes = slot.canvas_bgr.byteSize();
    if (output_rgb) {
        if (!rgaCvtBgrToRgb(slot.canvas_bgr, slot.rgb_nhwc)) {
            cv::Mat canvas_mat(dst_h, dst_w, CV_8UC3, slot.canvas_bgr.data());
            cv::Mat rgb;
            cv::cvtColor(canvas_mat, rgb, cv::COLOR_BGR2RGB);
            assignNhwcBytes(out_nhwc, rgb.data, nbytes);
            return true;
        }
        assignNhwcBytes(out_nhwc, slot.rgb_nhwc.data(), nbytes);
        return true;
    }

    assignNhwcBytes(out_nhwc, slot.canvas_bgr.data(), nbytes);
    return true;
}

bool rgaLetterboxImpl(const cv::Mat& bgr,
                      int dst_w,
                      int dst_h,
                      bool output_rgb,
                      int pad_gray,
                      std::vector<uint8_t>& out_nhwc,
                      LetterboxMeta& letterbox,
                      PreprocessBufferPool* buffer_pool) {
    if (bgr.empty() || dst_w <= 0 || dst_h <= 0) {
        return false;
    }

    if (buffer_pool) {
        PreprocessLetterboxSlot* slot = buffer_pool->letterboxSlot(dst_w, dst_h);
        if (slot && rgaLetterboxWithPool(bgr, dst_w, dst_h, output_rgb, pad_gray, out_nhwc,
                                         letterbox, *slot)) {
            return true;
        }
    }

    const float r = std::min(static_cast<float>(dst_w) / static_cast<float>(bgr.cols),
                             static_cast<float>(dst_h) / static_cast<float>(bgr.rows));
    const int new_w = std::max(1, static_cast<int>(std::round(bgr.cols * r)));
    const int new_h = std::max(1, static_cast<int>(std::round(bgr.rows * r)));
    const int pad_x = (dst_w - new_w) / 2;
    const int pad_y = (dst_h - new_h) / 2;

    letterbox = {};
    letterbox.enabled = true;
    letterbox.scale = r;
    letterbox.pad_x = pad_x;
    letterbox.pad_y = pad_y;
    letterbox.source_w = bgr.cols;
    letterbox.source_h = bgr.rows;

    cv::Mat src = bgr;
    if (!src.isContinuous()) {
        src = src.clone();
    }

    std::vector<uint8_t> canvas(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u,
                                 static_cast<uint8_t>(pad_gray));
    cv::Mat canvas_mat(dst_h, dst_w, CV_8UC3, canvas.data());

    const im_rect srect{0, 0, src.cols, src.rows};
    const im_rect drect{pad_x, pad_y, new_w, new_h};
    if (!rgaImprocessBgr(src, canvas_mat, dst_w, dst_h, srect, drect)) {
        cv::Mat resized;
        cv::resize(src, resized, cv::Size(new_w, new_h));
        resized.copyTo(canvas_mat(cv::Rect(pad_x, pad_y, new_w, new_h)));
    }

    out_nhwc = std::move(canvas);
    if (output_rgb) {
        return convertBgrToRgbBuffer(out_nhwc, dst_w, dst_h, true);
    }
    return true;
}

bool opencvLetterboxImpl(const cv::Mat& bgr,
                         int dst_w,
                         int dst_h,
                         bool output_rgb,
                         int pad_gray,
                         std::vector<uint8_t>& out_nhwc,
                         LetterboxMeta& letterbox) {
    const float r = std::min(static_cast<float>(dst_w) / static_cast<float>(bgr.cols),
                             static_cast<float>(dst_h) / static_cast<float>(bgr.rows));
    const int new_w = std::max(1, static_cast<int>(std::round(bgr.cols * r)));
    const int new_h = std::max(1, static_cast<int>(std::round(bgr.rows * r)));
    const int pad_x = (dst_w - new_w) / 2;
    const int pad_y = (dst_h - new_h) / 2;

    letterbox = {};
    letterbox.enabled = true;
    letterbox.scale = r;
    letterbox.pad_x = pad_x;
    letterbox.pad_y = pad_y;
    letterbox.source_w = bgr.cols;
    letterbox.source_h = bgr.rows;

    cv::Mat canvas(dst_h, dst_w, CV_8UC3, cv::Scalar(pad_gray, pad_gray, pad_gray));
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(new_w, new_h));
    resized.copyTo(canvas(cv::Rect(pad_x, pad_y, new_w, new_h)));

    cv::Mat out = canvas;
    if (output_rgb) {
        cv::cvtColor(canvas, out, cv::COLOR_BGR2RGB);
    }
    if (!out.isContinuous()) {
        out = out.clone();
    }
    out_nhwc.assign(out.data, out.data + static_cast<size_t>(dst_w * dst_h * 3));
    return true;
}

bool opencvStretchImpl(const cv::Mat& bgr,
                       int dst_w,
                       int dst_h,
                       bool output_rgb,
                       std::vector<uint8_t>& out_nhwc) {
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(dst_w, dst_h));
    if (output_rgb) {
        cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
    }
    if (!resized.isContinuous()) {
        resized = resized.clone();
    }
    out_nhwc.assign(resized.data, resized.data + static_cast<size_t>(dst_w * dst_h * 3));
    return true;
}

}  // namespace

bool rgaPreprocessAvailable() { return probeRgaOnce(); }

bool preprocessLetterboxBgr(const cv::Mat& bgr,
                            int dst_w,
                            int dst_h,
                            bool output_rgb,
                            int pad_gray,
                            bool prefer_rga,
                            std::vector<uint8_t>& out_nhwc,
                            LetterboxMeta& letterbox,
                            PreprocessBufferPool* buffer_pool) {
    if (bgr.empty() || dst_w <= 0 || dst_h <= 0) {
        return false;
    }
    const int gray = pad_gray > 0 ? pad_gray : kDefaultPadGray;
    if (prefer_rga && rgaPreprocessAvailable()) {
        if (rgaLetterboxImpl(bgr, dst_w, dst_h, output_rgb, gray, out_nhwc, letterbox,
                             buffer_pool)) {
            return true;
        }
    }
    return opencvLetterboxImpl(bgr, dst_w, dst_h, output_rgb, gray, out_nhwc, letterbox);
}

bool preprocessStretchBgr(const cv::Mat& bgr,
                          int dst_w,
                          int dst_h,
                          bool output_rgb,
                          bool prefer_rga,
                          std::vector<uint8_t>& out_nhwc) {
    if (bgr.empty() || dst_w <= 0 || dst_h <= 0) {
        return false;
    }
    if (prefer_rga && rgaPreprocessAvailable()) {
        cv::Mat dst;
        if (rgaResizeBgr(bgr, dst, dst_w, dst_h)) {
            if (!dst.isContinuous()) {
                dst = dst.clone();
            }
            out_nhwc.assign(dst.data, dst.data + static_cast<size_t>(dst_w * dst_h * 3));
            if (output_rgb) {
                return convertBgrToRgbBuffer(out_nhwc, dst_w, dst_h, true);
            }
            return true;
        }
    }
    return opencvStretchImpl(bgr, dst_w, dst_h, output_rgb, out_nhwc);
}

bool rgaCropBgr(const cv::Mat& src_bgr, cv::Mat& dst_bgr, int x, int y, int w, int h) {
    if (src_bgr.empty() || w <= 0 || h <= 0 || x < 0 || y < 0 || x + w > src_bgr.cols ||
        y + h > src_bgr.rows || src_bgr.type() != CV_8UC3) {
        return false;
    }
    cv::Mat src = src_bgr;
    if (!src.isContinuous()) {
        src = src.clone();
    }
    dst_bgr.create(h, w, CV_8UC3);
    if (!dst_bgr.isContinuous()) {
        return false;
    }

    const rga_buffer_handle_t src_handle =
        importbuffer_virtualaddr(src.data, src.cols, src.rows, RK_FORMAT_BGR_888);
    const rga_buffer_handle_t dst_handle =
        importbuffer_virtualaddr(dst_bgr.data, w, h, RK_FORMAT_BGR_888);
    if (src_handle == 0 || dst_handle == 0) {
        if (src_handle) {
            releasebuffer_handle(src_handle);
        }
        if (dst_handle) {
            releasebuffer_handle(dst_handle);
        }
        return false;
    }

    const rga_buffer_t src_buf = wrapbuffer_handle(src_handle, src.cols, src.rows, RK_FORMAT_BGR_888);
    const rga_buffer_t dst_buf = wrapbuffer_handle(dst_handle, w, h, RK_FORMAT_BGR_888);
    const im_rect rect{x, y, w, h};
    const IM_STATUS st = imcrop(src_buf, dst_buf, rect);
    releasebuffer_handle(src_handle);
    releasebuffer_handle(dst_handle);
    return st == IM_STATUS_SUCCESS;
}

bool rgaCropResizeBgr(const cv::Mat& src_bgr,
                      cv::Mat& dst_bgr,
                      int x,
                      int y,
                      int crop_w,
                      int crop_h,
                      int dst_w,
                      int dst_h) {
    if (src_bgr.empty() || crop_w <= 0 || crop_h <= 0 || dst_w <= 0 || dst_h <= 0 || x < 0 ||
        y < 0 || x + crop_w > src_bgr.cols || y + crop_h > src_bgr.rows) {
        return false;
    }
    const im_rect srect{x, y, crop_w, crop_h};
    const im_rect drect{0, 0, dst_w, dst_h};
    return rgaImprocessBgr(src_bgr, dst_bgr, dst_w, dst_h, srect, drect);
}

bool cropResizeBgrMat(const cv::Mat& src,
                      cv::Mat& dst,
                      int x,
                      int y,
                      int crop_w,
                      int crop_h,
                      int dst_w,
                      int dst_h,
                      bool prefer_rga) {
    if (src.empty() || crop_w <= 0 || crop_h <= 0) {
        return false;
    }
    const int out_w = dst_w > 0 ? dst_w : crop_w;
    const int out_h = dst_h > 0 ? dst_h : crop_h;
    if (prefer_rga && rgaPreprocessAvailable() &&
        rgaCropResizeBgr(src, dst, x, y, crop_w, crop_h, out_w, out_h)) {
        return true;
    }
    if (!cropBgrMat(src, dst, x, y, crop_w, crop_h, false)) {
        return false;
    }
    if (out_w == crop_w && out_h == crop_h) {
        return !dst.empty();
    }
    cv::Mat resized;
    if (!resizeBgrMat(dst, resized, out_w, out_h, false)) {
        return false;
    }
    dst = std::move(resized);
    return !dst.empty();
}

bool cropBgrMat(const cv::Mat& src, cv::Mat& dst, int x, int y, int w, int h, bool prefer_rga) {
    if (src.empty() || w <= 0 || h <= 0) {
        return false;
    }
    if (prefer_rga && rgaPreprocessAvailable() && rgaCropBgr(src, dst, x, y, w, h)) {
        return true;
    }
    const int x1 = std::max(0, x);
    const int y1 = std::max(0, y);
    const int x2 = std::min(src.cols, x + w);
    const int y2 = std::min(src.rows, y + h);
    if (x2 <= x1 || y2 <= y1) {
        return false;
    }
    dst = src(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
    return !dst.empty();
}

bool convertBgrToRgbBuffer(std::vector<uint8_t>& bgr_nhwc, int w, int h, bool prefer_rga) {
    if (bgr_nhwc.empty() || w <= 0 || h <= 0 ||
        bgr_nhwc.size() < static_cast<size_t>(w) * static_cast<size_t>(h) * 3u) {
        return false;
    }
    if (!prefer_rga || !rgaPreprocessAvailable()) {
        cv::Mat bgr(h, w, CV_8UC3, bgr_nhwc.data());
        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        if (!rgb.isContinuous()) {
            rgb = rgb.clone();
        }
        std::memcpy(bgr_nhwc.data(), rgb.data, bgr_nhwc.size());
        return true;
    }

    std::vector<uint8_t> rgb_storage(bgr_nhwc.size());
    const rga_buffer_handle_t bgr_handle =
        importbuffer_virtualaddr(bgr_nhwc.data(), w, h, RK_FORMAT_BGR_888);
    const rga_buffer_handle_t rgb_handle =
        importbuffer_virtualaddr(rgb_storage.data(), w, h, RK_FORMAT_RGB_888);
    if (bgr_handle == 0 || rgb_handle == 0) {
        if (bgr_handle) {
            releasebuffer_handle(bgr_handle);
        }
        if (rgb_handle) {
            releasebuffer_handle(rgb_handle);
        }
        cv::Mat bgr(h, w, CV_8UC3, bgr_nhwc.data());
        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        std::memcpy(bgr_nhwc.data(), rgb.data, bgr_nhwc.size());
        return true;
    }
    const rga_buffer_t bgr_buf = wrapbuffer_handle(bgr_handle, w, h, RK_FORMAT_BGR_888);
    const rga_buffer_t rgb_tensor = wrapbuffer_handle(rgb_handle, w, h, RK_FORMAT_RGB_888);
    const IM_STATUS st = imcvtcolor(bgr_buf, rgb_tensor, RK_FORMAT_BGR_888, RK_FORMAT_RGB_888);
    releasebuffer_handle(bgr_handle);
    releasebuffer_handle(rgb_handle);
    if (st != IM_STATUS_SUCCESS) {
        cv::Mat bgr(h, w, CV_8UC3, bgr_nhwc.data());
        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        std::memcpy(bgr_nhwc.data(), rgb.data, bgr_nhwc.size());
        return true;
    }
    assignNhwcBytes(bgr_nhwc, rgb_storage.data(), rgb_storage.size());
    return true;
}

bool resizeBgrMat(const cv::Mat& src, cv::Mat& dst, int dst_w, int dst_h, bool prefer_rga) {
    if (src.empty() || dst_w <= 0 || dst_h <= 0) {
        return false;
    }
    if (prefer_rga && rgaPreprocessAvailable() && rgaResizeBgr(src, dst, dst_w, dst_h)) {
        return true;
    }
    cv::resize(src, dst, cv::Size(dst_w, dst_h), 0, 0, cv::INTER_AREA);
    return !dst.empty();
}

}  // namespace fridge
