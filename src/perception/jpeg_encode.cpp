#include "fridge/perception/jpeg_encode.hpp"

#include <opencv2/imgproc.hpp>

#include <jpeglib.h>
#include <vector>

namespace fridge {

bool encodeJpegBgr(const cv::Mat& bgr, std::vector<uchar>& out, int quality) {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        return false;
    }

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    if (!rgb.isContinuous()) {
        rgb = rgb.clone();
    }

    quality = std::max(1, std::min(100, quality));

    jpeg_compress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);

    unsigned char* buffer = nullptr;
    unsigned long buffer_size = 0;
    jpeg_mem_dest(&cinfo, &buffer, &buffer_size);

    cinfo.image_width = static_cast<JDIMENSION>(rgb.cols);
    cinfo.image_height = static_cast<JDIMENSION>(rgb.rows);
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;
    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    jpeg_start_compress(&cinfo, TRUE);

    while (cinfo.next_scanline < cinfo.image_height) {
        JSAMPROW row[1] = {rgb.ptr<uchar>(static_cast<int>(cinfo.next_scanline))};
        jpeg_write_scanlines(&cinfo, row, 1);
    }

    jpeg_finish_compress(&cinfo);
    out.assign(buffer, buffer + buffer_size);
    free(buffer);
    jpeg_destroy_compress(&cinfo);
    return !out.empty();
}

}  // namespace fridge
