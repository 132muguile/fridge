#!/usr/bin/env python3
"""Run new_box_best_rk3566.rknn once and print raw class_id histogram."""
import ctypes
import sys
from pathlib import Path

import cv2
import numpy as np

RKNN = ctypes.CDLL("librknnrt.so")

RKNN_QUERY_IN_OUT_NUM = 0
RKNN_QUERY_INPUT_ATTR = 1
RKNN_QUERY_OUTPUT_ATTR = 2
RKNN_TENSOR_UINT8 = 3
RKNN_TENSOR_NHWC = 1


class rknn_input_output_num(ctypes.Structure):
    _fields_ = [("n_input", ctypes.c_uint32), ("n_output", ctypes.c_uint32)]


class rknn_input(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("buf", ctypes.c_void_p),
        ("size", ctypes.c_uint32),
        ("pass_through", ctypes.c_uint8),
        ("type", ctypes.c_uint32),
        ("fmt", ctypes.c_uint32),
    ]


class rknn_output(ctypes.Structure):
    _fields_ = [
        ("want_float", ctypes.c_uint8),
        ("is_prealloc", ctypes.c_uint8),
        ("index", ctypes.c_uint32),
        ("buf", ctypes.c_void_p),
        ("size", ctypes.c_uint32),
    ]


def decode_yolo(out, nc, nb, conf=0.25):
    dets = []
    for i in range(nb):
        x = out[0, i]
        y = out[1, i]
        w = out[2, i]
        h = out[3, i]
        cls_scores = out[4 : 4 + nc, i]
        cid = int(np.argmax(cls_scores))
        score = float(cls_scores[cid])
        if score < conf:
            continue
        dets.append((cid, score, x, y, w, h))
    return dets


def main():
    model = Path(sys.argv[1] if len(sys.argv) > 1 else "models/new_box_best_rk3566.rknn")
    image = Path(sys.argv[2] if len(sys.argv) > 2 else "logs/detect_submit.ppm")
    data = model.read_bytes()
    ctx = ctypes.c_uint64(0)
    ret = RKNN.rknn_init(ctypes.byref(ctx), data, len(data), 0, None)
    if ret != 0:
        print(f"rknn_init failed: {ret}")
        return 1

    io = rknn_input_output_num()
    RKNN.rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, ctypes.byref(io), ctypes.sizeof(io))

    bgr = cv2.imread(str(image))
    if bgr is None:
        print(f"cannot read {image}")
        return 1

    iw = ih = 640
    rgb = cv2.cvtColor(cv2.resize(bgr, (iw, ih)), cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    inp = rknn_input(0, rgb.ctypes.data, iw * ih * 3, 0, RKNN_TENSOR_UINT8, RKNN_TENSOR_NHWC)
    RKNN.rknn_inputs_set(ctx, 1, ctypes.byref(inp))
    RKNN.rknn_run(ctx, None)

    out = rknn_output(1, 0, 0, None, 0)
    RKNN.rknn_outputs_get(ctx, 1, ctypes.byref(out), None)
    buf = ctypes.cast(out.buf, ctypes.POINTER(ctypes.c_float))
    nb = 8400
    nc = 5
    arr = np.ctypeslib.as_array(buf, shape=(9, nb)).copy()
    RKNN.rknn_outputs_release(ctx, 1, ctypes.byref(out))
    RKNN.rknn_destroy(ctx)

    dets = decode_yolo(arr, nc, nb, conf=0.25)
    names = ["fruit", "vegetable", "drink", "packaged_food", "meat"]

    print(f"model={model} image={image} ({bgr.shape[1]}x{bgr.shape[0]}) classes={nc} dets={len(dets)}")
    hist = {i: 0 for i in range(nc)}
    for cid, score, x, y, w, h in dets:
        hist[cid] += 1
        print(f"  class_id={cid} name={names[cid]} score={score:.3f}")
    print("histogram:", {f"id{k}": v for k, v in hist.items() if v})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
