#!/usr/bin/env python3
"""Convert best.onnx to best.rknn on PC (requires rknn-toolkit2). Run on x86 host, deploy .rknn to board."""

import argparse
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default="../best.onnx")
    parser.add_argument("--rknn", default="../models/best.rknn")
    parser.add_argument("--platform", default="rk3576")
    args = parser.parse_args()

    try:
        from rknn.api import RKNN
    except ImportError:
        print("Install rknn-toolkit2 on PC: pip install rknn-toolkit2", file=sys.stderr)
        return 1

    rknn = RKNN(verbose=True)
    if rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform=args.platform) != 0:
        return 2
    if rknn.load_onnx(model=args.onnx) != 0:
        return 3
    if rknn.build(do_quantization=False) != 0:
        return 4
    if rknn.export_rknn(args.rknn) != 0:
        return 5
    rknn.release()
    print("exported:", args.rknn)
    return 0

if __name__ == "__main__":
    sys.exit(main())
