RKNN models for RK3566 (pre-built, place under models/):

- hand_rk3566_fp16.rknn  (current)  YOLOv8 hand detector
  Output dims [1,5,3549] (single class). Memory layout: ch-major  data[channel * num_boxes + box]
  config: "model_path": "models/hand_rk3566_fp16.rknn", "rknn_output_layout": "ch-major"

Decode notes:
- Channels in ch-major are [cx, cy, w, h, conf]; conf must be non-zero.
- If [decode-dump] shows ch-major conf-block zeros=3549/3549, the .rknn export is broken
  (classification branch missing) — replace the model file; conversion is done off-device.
- Input is letterboxed to the model input size, RGB, uint8 (RKNN normalizes /255).

- fruit_rk3566_fp16.rknn  YOLOv8 fruit/item detector (640x640, use this)
  Output dims [1,38,8400] (34 classes). Memory layout: ch-major.
  config: item_model_path=models/fruit_rk3566_fp16.rknn, item_rknn_output_layout=ch-major
