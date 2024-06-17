#!/usr/bin/env python3
"""Probe RKNN input format and draw decoded boxes on the source image.

Run on board:
    python3 tools/rknn_format_probe.py [image.jpg]
Default image: logs/detect_submit.ppm

Writes logs/probe_boxes.jpg (best format) for visual check vs hand position.
"""
import sys
import numpy as np
import cv2

try:
    from rknnlite.api import RKNNLite
except ImportError:
    print("rknnlite not found. Run on the board.")
    sys.exit(1)

MODEL = "models/hand_rk3566_fp16.rknn"
SIZE = 416
CONF = 0.25
NMS = 0.45


def letterbox_meta(img, size, pad=114):
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh))
    out = np.full((size, size, 3), pad, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = resized
    return out, r, px, py


def decode_rows(out, fmt, scale, pad_x, pad_y, in_w, in_h):
    """out: [N,5] ch-major rows -> list of (x1,y1,x2,y2,score) in source image pixels."""
    boxes = []
    for i in range(out.shape[0]):
        row = out[i]
        score = float(row[4])
        if score < CONF:
            continue
        a, b, c, d = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if fmt == "xyxy":
            x1, y1, x2, y2 = a, b, c, d
        else:
            cx, cy, bw, bh = a, b, c, d
            if cx <= 1.5 and cy <= 1.5 and bw <= 1.5 and bh <= 1.5:
                cx, cy, bw, bh = cx * in_w, cy * in_h, bw * in_w, bh * in_h
            x1, y1 = cx - bw * 0.5, cy - bh * 0.5
            x2, y2 = cx + bw * 0.5, cy + bh * 0.5
        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale
        boxes.append((x1, y1, x2, y2, score))
    return boxes


def nms(boxes, iou_thresh=NMS):
    if not boxes:
        return []
    arr = np.array([[b[0], b[1], b[2], b[3], b[4]] for b in boxes], dtype=np.float32)
    x1, y1, x2, y2, scores = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return [boxes[i] for i in keep]


def draw_boxes(img, boxes, color, label):
    vis = img.copy()
    for b in boxes[:8]:
        x1, y1, x2, y2, s = b
        p1 = (int(x1), int(y1))
        p2 = (int(x2), int(y2))
        cv2.rectangle(vis, p1, p2, color, 2)
        cv2.putText(vis, f"{label}{s:.2f}", (p1[0], max(12, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return vis


def run_one(rknn, img_bgr, pname, base, rgb, fmt):
    h, w = img_bgr.shape[:2]
    if pname == "letterbox":
        inp_img, scale, pad_x, pad_y = letterbox_meta(base, SIZE)
        in_w = in_h = SIZE
    else:
        inp_img = base
        scale, pad_x, pad_y = 1.0, 0, 0
        in_w = in_h = SIZE

    im = cv2.cvtColor(inp_img, cv2.COLOR_BGR2RGB) if rgb else inp_img
    out = rknn.inference(inputs=[np.expand_dims(im, 0)])[0][0]
    if out.ndim == 2 and out.shape[0] < out.shape[1]:
        out = out.transpose()
    scores = out[:, 4]
    smax = float(np.max(scores))
    boxes = nms(decode_rows(out, fmt, scale, pad_x, pad_y, in_w, in_h))
    tag = f"{pname} {'RGB' if rgb else 'BGR'} {fmt}"
    print(f"  [{tag}] score_max={smax:.4f}  dets@{CONF}={len(boxes)}")
    for j, b in enumerate(boxes[:3]):
        print(f"      #{j} xyxy=({b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}) conf={b[4]:.3f}")
    return smax, boxes, tag


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "logs/detect_submit.ppm"
    img = cv2.imread(src)
    if img is None:
        print(f"cannot read {src}")
        return
    print(f"image {src} {img.shape[1]}x{img.shape[0]}")

    rknn = RKNNLite()
    rknn.load_rknn(MODEL)
    rknn.init_runtime()

    best = (0.0, [], None, None)
    for pname, base in [("letterbox", img), ("stretch", cv2.resize(img, (SIZE, SIZE)))]:
        for rgb in (True, False):
            for fmt in ("cxcywh", "xyxy"):
                smax, boxes, tag = run_one(rknn, img, pname, base, rgb, fmt)
                if smax > best[0]:
                    best = (smax, boxes, tag, pname)

    print("-" * 50)
    print(f"BEST score: {best[0]:.4f}  ({best[2]})")
    if best[1]:
        vis = draw_boxes(img, best[1], (0, 255, 0), "")
        cv2.imwrite("logs/probe_boxes.jpg", vis)
        print("saved logs/probe_boxes.jpg  (green boxes = decoded dets on submit frame)")
        print("If boxes land on hand -> C++ decode OK, tune ROI/conf.")
        print("If boxes wrong vs hand -> try other fmt line above or check letterbox.")
    rknn.release()


if __name__ == "__main__":
    main()
