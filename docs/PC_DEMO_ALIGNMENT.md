# 板端与 PC hand_fridge 对齐说明

PC 参考路径（只读对照，不在板子上修改）：

`/media/muguile/2420A64D8EA4D2EB/Project/Python/hand_fridge`

## 模型

| PC | 板端 |
|----|------|
| `hand_best_ft`（YOLO / PyTorch） | **`models/hand_rk3566_fp16.rknn`**（唯一 RKNN，416×416，输出 `[1,5,3549]` ch-major） |

`config/default.json` 中 `model_path` 必须为 `models/hand_rk3566_fp16.rknn`。不要用 640 的 `best.onnx` 直接混用。

## 流水线对照

```text
PC 每一帧                         板端 fridge_gesture
─────────────────────────────────────────────────────────
1. YOLO 检测 (hand_best_ft)   →  异步 RKNN + YoloV8 解码 (cx,cy,w,h + letterbox)
2. ByteTrack 稳定 track_id    →  HandTracker：high 新建 + low 仅续轨 (ByteTrack 思路)
3. 状态机 ROI outside/inside  →  GestureRecognizer + HandTracker::updateZone
4. 画面 + JSONL 事件          →  OpenCV 窗口 / HTTP 流 + event_jsonl_path
```

## 与 PC 一致的要点

- **检测**：全图检测（`detect_roi_crop=false`），letterbox 预处理与训练一致。
- **跟踪**：双阈值 `conf_threshold` / `low_track_threshold`，低分框不新建 track。
- **状态机**：手中心在青色 ROI 内 → `inside`，外 → `outside`；`dwell_frames` 后 `put_in` / `take_out`。
- **主目标**：仅 ROI 内 track 可作为 primary，ROI 外误检会删除。

## 板端额外能力（PC 无或不同）

- 异步 RKNN（主循环不阻塞）
- 推理调度：无 track 时强制 scan、有运动加速、有 track 时低频校正
- LK 光流 + Kalman 中间帧补帧
- `rknn_miss` 超阈值后 stale/lost，避免旧框常驻
- `debug_draw_pipeline`：红/橙/绿/蓝分阶段画框（调试）

调试完成后建议：`debug_draw_pipeline=false`，`conf_threshold` 与 PC 一致（约 0.25~0.35）。

## 运行

```bash
cd /home/cat/fridge1/build && cmake --build . -j4
./tools/fridge_hand_fridge.sh    # 本地窗口，等同 PC 显示
./tools/fridge_stream.sh         # HTTP 流
```

事件 JSONL（若配置了 `event_jsonl_path`）每行一条，便于与 PC `jsonl` 对比。

## RKNN 分数为 0 时的诊断（先别调 ROI/tracker）

日志应同时出现：

```text
ch_major_max=... box_major_max=... tensor[17745] min=... max=...
```

| 现象 | 含义 |
|------|------|
| `tensor max≈0` | RKNN 没出有效输出或输入全黑/错 |
| `tensor max` 大、`ch_major_max=0`、`box_major_max` 高 | 输出 layout 应按 **box-major** 读：`rknn_output_layout": "box-major"` |
| 两者都高但 `max=0` | 已用错 layout 解码，改 `rknn_output_layout` |
| `ch_major_max` 高 | `rknn_output_layout": "ch-major"` |
| `box_major_max` 高（hand_rk3566_fp16 典型） | **`rknn_output_layout": "box-major"`**（勿用 model/dims 推断） |

保存的实际输入图（与 stream 画面无关）：

- `logs/detect_submit.ppm` — 送进 `HandDetector::detect` 的 BGR（可能已缩放到 `detect_max_width`）
- `logs/rknn_input.ppm` — letterbox/resize 后的 **416×416 RGB**，即 RKNN 真正吃的图

（板端不写 JPEG，避免 OpenEXR/imgcodecs 运行时依赖；PC 可用 ImageMagick/ffmpeg 转 PNG 再对比。）

用同一张 `rknn_input.ppm` 在 PC 上跑 ONNX / rknn-toolkit2 模拟对比。

A/B 配置（`config/default.json`）：

- `rknn_input_rgb`: `false` → 不转 RGB，测 BGR 通道是否反了
- `rknn_letterbox`: `false` → stretch，测预处理是否与导出一致
- `rknn_output_layout`: `"ch-major"` / `"box-major"` / `"model"`
