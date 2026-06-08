RKNN models for RK3566 (pre-built, place under models/):

- hand_rk3566_fp16.rknn  (current)  YOLOv8 hand detector
  Output dims [1,5,3549] (single class). Memory layout: ch-major  data[channel * num_boxes + box]
  config: "model_path": "models/hand_rk3566_fp16.rknn", "rknn_output_layout": "ch-major"

Decode notes:
- Channels in ch-major are [cx, cy, w, h, conf]; conf must be non-zero.
- If [decode-dump] shows ch-major conf-block zeros=3549/3549, the .rknn export is broken
  (classification branch missing) — replace the model file; conversion is done off-device.
- Input is letterboxed to the model input size, RGB, uint8 (RKNN normalizes /255).

- best_wuping_rk3566.rknn  YOLOv8 item detector (640x640, RK3566, use this)
  Output dims [1,9,8400] (5 classes). Memory layout: ch-major.
  labels: fruit, vegetable, drink, packaged_food, meat (config/wuping_data.yaml)
  config: item_model_path=models/best_wuping_rk3566.rknn
           item_class_names_path=config/wuping_data.yaml

- fruit_rk3566_fp16.rknn  (legacy 34-class, output [1,38,8400])
  labels: config/data_fruit34.yaml
