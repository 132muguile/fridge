RKNN models for RK3576:

- hand_rk3576_fp16.rknn  (current)  YOLOv8 hand detector
  Output dims [1,5,3549] (single class). Memory layout: ch-major  data[channel * num_boxes + box]
  config: "model_path": "models/hand_rk3576_fp16.rknn", "rknn_output_layout": "ch-major"

Decode notes:
- Channels in ch-major are [cx, cy, w, h, conf]; conf must be non-zero.
- If [decode-dump] shows ch-major conf-block zeros=3549/3549, the export dropped the
  classification branch -> re-export (verify ONNX conf channel non-zero first).
- Input is letterboxed to the model input size, RGB, uint8 (RKNN normalizes /255).

Convert from ONNX on PC:
  python3 tools/export_onnx_to_rknn.py --onnx best.onnx --rknn models/hand_rk3576_fp16.rknn
