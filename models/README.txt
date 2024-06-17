RKNN models for RK3566 (pre-built, place under models/):

- hand_rk3566_fp16.rknn  (current)  YOLOv8 hand detector
  Output dims [1,5,3549] (single class). Memory layout: ch-major  data[channel * num_boxes + box]
  config: "model_path": "models/hand_rk3566_fp16.rknn", "rknn_output_layout": "ch-major"

Decode notes:
- Channels in ch-major are [cx, cy, w, h, conf]; conf must be non-zero.
- If [decode-dump] shows ch-major conf-block zeros=3549/3549, the .rknn export is broken
  (classification branch missing) — replace the model file; conversion is done off-device.
- Input is letterboxed to the model input size, RGB, uint8 (RKNN normalizes /255).

- new_box_best_rk3566.rknn  YOLOv8 item detector (640x640, RK3566, current)
  Output dims [1,9,8400] (5 classes). Memory layout: ch-major.
  labels: drinks, fruit, meat, packaged_food, vegetable (config/new_box_data.yaml)
  config: item_model_path=models/new_box_best_rk3566.rknn
           item_class_names_path=config/new_box_data.yaml

- best_wuping_rk3566.rknn  (legacy) same layout as new_box; kept for rollback
  labels: config/wuping_data.yaml

- fruit_rk3566_fp16.rknn  (legacy 34-class, output [1,38,8400])
  labels: config/data_fruit34.yaml
