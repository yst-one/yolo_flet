# yolo-flet

在 Flet 应用中直接调用 [Ultralytics YOLO Flutter 官方插件](https://pub.dev/packages/ultralytics_yolo) 的推理服务，支持 Android / iOS。

- 最新版本：`flet>=1.1.4` + `ultralytics_yolo ^0.9.9`（Flutter >= 3.47.0 / Dart >= 3.13.0）
- 单图 / 相机帧统一走高速二进制 DataChannel（`detect_objects` / `detect_frame`），可选 invokeMethod 兼容模式
- 返回强类型 `DetectionResult`（像素坐标 + 归一化坐标 + 类别 + 置信度），并提供 `last_stats` 原生耗时分解
- 支持官方模型 ID、Flet assets、本地绝对路径、`internal://`、远程 URL，支持运行时切换模型（含 GPU/CPU 后端）与动态调整阈值

## 安装

在 Flet 应用的 `pyproject.toml` 中加依赖：

```toml
dependencies = [
  "yolo-flet @ git+https://github.com/yst-one/yolo_flet",
  "flet>=1.1.4",
]
```

或使用 PyPI 版本：

```toml
dependencies = [
  "yolo-flet>=0.2.0",
  "flet>=1.1.4",
]
```

构建 APK / IPA：

```bash
flet build apk -v
# 或
flet build ipa -v
```

扩展的 Flutter 部分由 Flet CLI 自动从 `src/flutter/yolo_flet` 加载，无需手动修改宿主的 `pubspec.yaml`。

> **注意**：Flet 1.1.4 的 Android/iOS 模板默认固定 `material_ui: 1.6.0`、`cupertino_ui: 1.1.2`，而 `ultralytics_yolo 0.9.9` 需要 `material_ui ^1.11.1`、`cupertino_ui ^1.1.7`。请在应用 `pyproject.toml` 中覆盖：
>
> ```toml
> [tool.flet.flutter.pubspec.dependencies]
> material_ui = "^1.14.0"
> cupertino_ui = "^1.1.8"
> ```

## 快速开始

把模型文件（如 `yolo26n_int8.tflite`）放到应用 `assets_dir` 下，然后传 **asset 文件名**（不要传开发机的绝对路径）：

```python
import flet as ft
from yolo_flet import YoloService, DetectionResult

MODEL_ASSET = "yolo26n_int8.tflite"  # 位于 assets_dir 下


async def main(page: ft.Page):
    yolo = YoloService(
        src=MODEL_ASSET,               # 也可用官方模型 ID "yolo26n" 或 https:// 链接
        confidence_threshold=0.25,
        iou_threshold=0.5,
        num_items_threshold=30,
        on_model_load=lambda e: print("模型已加载:", e.src, e.task),
        on_model_error=lambda e: print("模型加载失败:", e.error),
    )
    # Flet 1.1+ 服务创建后自动注册到当前 page，无需 page.services.append()

    async def detect(_):
        image = open("assets/test.jpg", "rb").read()
        items: list[DetectionResult] = await yolo.detect_objects(image)
        for d in items:
            print(d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2)

    page.add(ft.Button("检测", on_click=detect))


ft.run(main, assets_dir="assets")
```

## API

| 成员 | 说明 |
|---|---|
| `YoloService(src, task=None, use_gpu=True, confidence_threshold=0.25, iou_threshold=0.5, num_items_threshold=30, ...)` | 创建并自动注册 YOLO 服务 |
| `await detect_objects(image, timeout=30, *, transport="channel") -> list[DetectionResult]` | 单图推理；默认 `channel` 走二进制 DataChannel，`transport="method"` 走 invokeMethod |
| `await detect_frame(image, timeout=30) -> list[DetectionResult]` | 单帧推理（DataChannel，适合相机流，需串行 await） |
| `await load_model(timeout=120) -> dict` | 等待模型加载完成，返回 `{"loaded", "src", "task"}` |
| `await switch_model(src, task=None, *, use_gpu=None, timeout=120) -> dict` | 运行时切换模型 / 加速后端 |
| `await set_thresholds(confidence_threshold=None, iou_threshold=None, num_items_threshold=None)` | 动态调整阈值 |
| `await get_model_info() -> dict` | 查询加载状态、任务类型、阈值 |
| `last_stats: dict` | 最近一次推理的耗时分解：`total_ms` / `py_to_dart_ms` / `dart_native_ms` / `method_overhead_ms` / `dart_to_py_ms` / `speed` / `pre_ms` / `inference_ms` / `post_ms` / `accelerator` |
| `on_model_load` / `on_model_error` | 模型加载成功 / 失败事件 |
| `close()` | 释放等待中的请求 |

## 性能与调优

真机实测（天玑 9500 / Android 17，`yolo26n_int8.tflite`，640×640，20 帧均值）：

| 后端 + 传输 | 端到端 | 原生耗时分解 |
|---|---|---|
| GPU + DataChannel（默认） | **71.3 ms** | 27.8 ms（pre 4.6 / infer 21.8 / post 1.5） |
| GPU + invokeMethod | 86.9 ms | 32.5 ms |
| CPU + DataChannel | 89.9 ms | 48.5 ms |
| CPU + invokeMethod | 110.7 ms | 49.7 ms |

- `detect_objects` / `detect_frame` 默认走 DataChannel，比 invokeMethod 快约 15 ms（省去 base64/JSON 编解码）。
- `use_gpu=True` 默认会尝试 NPU → GPU → CPU 阶梯；可通过 `switch_model(..., use_gpu=False)` 切 CPU 对比。
#### 通道耗时分解（GPU + DataChannel，末帧采样）

| 段 | 耗时 | 说明 |
|---|---|---|
| Python → Dart（DataChannel） | **0.5 ms** | 二进制 native port 直传，90 KB JPEG |
| Dart ↔ Native（MethodChannel + JPEG 解码） | **54.5 ms** | 含原生 24.8 ms（`pre 4.6 / infer 18.8 / post 1.3`），**额外开销 ≈ 29.7 ms** |
| Dart → Python（DataChannel + JSON 解析） | **8.0 ms** | 回传检测结果 |
| Python 侧调度 / 结果构造 | ≈ 7 ms | 与 20 帧均值的差 |

也就是说 **Python ↔ Dart 本身仅约 8.5 ms**，真正的大头是 **Dart ↔ Native 的 MethodChannel 往返 + `BitmapFactory.decodeByteArray` JPEG 解码（约 30 ms）**。要进一步压低相机流延迟，建议：
  1. 使用 `ultralytics_yolo` 的原生 `YOLOView` 相机预览（帧不经过 Python）；
  2. 对输入图片做适当缩小/压缩（带宽与精度权衡）；
  3. 换用小输入尺寸（如 320/416）重新导出的量化模型。
- 部分新 SoC（如天玑 9500 + Android 17）的 LiteRT NPU 编译器插件会被系统拒绝，日志出现 `NPU accelerator could not be loaded`，此时自动回退 GPU；骁龙设备可在应用 `pyproject.toml` 的 `[tool.flet.android].gradle_dependencies` 中添加 `com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.5.0` 启用 Hexagon NPU。

### `DetectionResult` 字段

`x1, y1, x2, y2`（原始像素）、`x1_norm, y1_norm, x2_norm, y2_norm`（归一化 0~1）、`class_`, `class_name`, `confidence`。

### `src` 支持的形式

| 形式 | 示例 | 说明 |
|---|---|---|
| Flet asset 文件名 | `"yolo26n_int8.tflite"` | 推荐；放在 `assets_dir` 下，由 Flet 解析到设备实际路径 |
| 官方模型 ID | `"yolo26n"` | 首次使用自动下载并缓存，App 包无需携带模型 |
| 远程 URL | `"https://.../yolo26n_w8a32.tflite"` | 自动下载到应用存储 |
| 绝对路径 / `internal://` | `"/data/user/0/.../model.tflite"` | 直接传给原生插件 |

`task` 可显式指定 `detect / segment / semantic / depth / classify / pose / obb`；留空时由模型 metadata 自动推断。

## 示例

`examples/yolo_flet_example` 是可直接在真机运行的完整示例（单次检测、连续帧检测、模型信息、阈值切换、GPU/CPU × 传输方式性能基准）：

```bash
cd examples/yolo_flet_example
uv sync
flet build apk -v
```

## 文档

`docs/` 目录包含 mkdocs 文档源码。

[GitHub 仓库](https://github.com/yst-one/yolo_flet)
