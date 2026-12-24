# yolo-flet

在 Flet 应用中直接调用 [Ultralytics YOLO Flutter 官方插件](https://pub.dev/packages/ultralytics_yolo) 的推理服务，支持 Android / iOS。

- **仅使用 Dedicated DataChannel 传输推理图像**：`detect_objects` 与 `detect_frame` 共用同一条 Flet 1.1 专用二进制通道，不走 invokeMethod / base64，避免图像编解码开销。
- invokeMethod 仅用于控制面（加载/切换模型、阈值、模型信息），不传输任何图像数据。
- 返回强类型 `DetectionResult`（像素坐标 + 归一化坐标 + 类别 + 置信度），并通过 `last_stats` 提供逐段耗时分解。
- 支持官方模型 ID、Flet assets、本地绝对路径、`internal://`、远程 URL，支持运行时切换模型与加速后端（NPU→GPU→CPU）。
- 版本：`flet>=1.1.4` + `ultralytics_yolo ^0.9.9`（Flutter >= 3.47.0 / Dart >= 3.13.0）。

## 安装

在 Flet 应用的 `pyproject.toml` 中加入依赖：

```toml
dependencies = [
  "yolo-flet>=0.2.0",
  "flet>=1.1.4",
]
```

或直接引用 GitHub：

```toml
[tool.uv.sources]
yolo-flet = { git = "https://github.com/yst-one/yolo_flet.git" }
```

> **必须覆盖 Flutter 依赖**：Flet 1.1.4 模板默认固定 `material_ui: 1.6.0`、`cupertino_ui: 1.1.2`，与 `ultralytics_yolo 0.9.9` 冲突。在应用 `pyproject.toml` 中添加：
>
> ```toml
> [tool.flet.flutter.pubspec.dependencies]
> material_ui = "^1.14.0"
> cupertino_ui = "^1.1.8"
> ```

扩展的 Flutter 部分由 Flet CLI 自动从 `src/flutter/yolo_flet` 加载，无需手动修改宿主 `pubspec.yaml`。

构建 / 安装到真机：

```bash
flet build apk -v
# 或 iOS
flet build ipa -v
```

> 本扩展依赖 Flet 1.1 的 Dedicated DataChannel（`PythonBridge` native port），请在**打包后的 Android/iOS 应用**中运行；`flet run` 桌面模式不适用。

## 准备模型

把 `.tflite` 模型放到应用 `assets_dir` 下（例如 `assets/yolo26n_int8.tflite`），并在 `ft.run(..., assets_dir="assets")` 中声明该目录。传参时只传 **asset 文件名**，不要传开发机绝对路径。

官方 Android 模型可从 [yolo-flutter-app v0.7.0](https://github.com/ultralytics/yolo-flutter-app/releases/tag/v0.7.0) 获取，例如 `yolo26n_int8.tflite`（约 3 MB，640×640）。

## 快速开始

```python
from pathlib import Path

import flet as ft

from yolo_flet import YoloService, DetectionResult, YoloModelLoadEvent, YoloModelErrorEvent

ASSETS_DIR = Path(__file__).parent / "assets"
MODEL_ASSET = "yolo26n_int8.tflite"
IMAGE_ASSET = "test.jpg"


async def main(page: ft.Page):
    status = ft.Text("模型加载中...")

    async def on_load(e: YoloModelLoadEvent):
        status.value = f"已加载: {e.src} ({e.task or 'auto'})"
        page.update()

    async def on_error(e: YoloModelErrorEvent):
        status.value = f"加载失败: {e.error}"
        page.update()

    # Flet 1.1+ 服务创建后自动注册到 page，无需 page.services.append()
    yolo = YoloService(
        src=MODEL_ASSET,
        confidence_threshold=0.25,
        iou_threshold=0.5,
        num_items_threshold=30,
        on_model_load=on_load,
        on_model_error=on_error,
    )

    async def detect(_):
        image = (ASSETS_DIR / IMAGE_ASSET).read_bytes()
        items: list[DetectionResult] = await yolo.detect_objects(image)
        lines = [
            f"{d.class_name} {d.confidence:.2f} [{d.x1:.0f},{d.y1:.0f},{d.x2:.0f},{d.y2:.0f}]"
            for d in items
        ]
        status.value = f"检测到 {len(items)} 个目标\n" + "\n".join(lines)
        page.update()

    page.add(status, ft.Button("检测", on_click=detect))


ft.run(main, assets_dir="assets")
```

## Dedicated DataChannel 工作原理

```
Python  ──[4B request id][JPEG/PNG]──▶  Dart  ──MethodChannel──▶  Native (LiteRT / Core ML)
Python  ◀─[4B request id][JSON]───────  Dart  ◀─────────────────  Native
```

- 服务初始化时调用 `control.backend.openDataChannel()` 打开专用通道，并通过 `on_data_channel_open` 事件把 `channel_id` 交给 Python 绑定。
- Python 侧分配 4 字节小端 `request_id` 与图像字节拼接后发送；Dart 侧用该 id 原样回传结果 JSON，保证多请求匹配。
- Dart 侧采用**最新帧优先**队列：推理忙时新帧覆盖待处理帧，不会积压；Python 侧用 `asyncio.Lock` 串行化请求，避免并发调用时因丢帧导致 future 超时。
- 控制面方法（`loadModel` / `switchModel` / `setThresholds` / `getModelInfo`）仍走 invokeMethod，只传少量标量参数。

## API

| 成员 | 说明 |
|---|---|
| `YoloService(src, task=None, use_gpu=True, confidence_threshold=0.25, iou_threshold=0.5, num_items_threshold=30, ...)` | 创建并自动注册 YOLO 服务 |
| `await detect_objects(image, timeout=30) -> list[DetectionResult]` | 单图推理（Dedicated DataChannel，与 `detect_frame` 等价） |
| `await detect_frame(image, timeout=30) -> list[DetectionResult]` | 单帧推理（Dedicated DataChannel，适合相机流） |
| `await load_model(timeout=120) -> dict` | 等待模型加载完成，返回 `{"loaded", "src", "task"}` |
| `await switch_model(src, task=None, *, use_gpu=None, timeout=120) -> dict` | 运行时切换模型 / 加速后端 |
| `await set_thresholds(confidence_threshold=None, iou_threshold=None, num_items_threshold=None)` | 动态调整置信度、IoU、最大检测数 |
| `await get_model_info() -> dict` | 查询加载状态、任务类型、当前阈值 |
| `last_stats: dict` | 最近一次推理的耗时分解，见下表 |
| `on_data_channel_open` / `on_model_load` / `on_model_error` | 通道就绪 / 模型加载成功 / 加载失败事件 |
| `close()` | 释放等待中的请求（页面关闭时调用） |

### `DetectionResult` 字段

| 字段 | 说明 |
|---|---|
| `x1, y1, x2, y2` | 检测框像素坐标（基于原图） |
| `x1_norm, y1_norm, x2_norm, y2_norm` | 归一化坐标（0~1） |
| `class_` / `class_name` | 类别名称 |
| `confidence` | 置信度（0~1） |

### `last_stats` 字段

| 字段 | 说明 |
|---|---|
| `total_ms` | Python 侧端到端耗时 |
| `py_to_dart_ms` | Python → Dart DataChannel 去程 |
| `dart_native_ms` | Dart ↔ Native MethodChannel 往返（含原生推理） |
| `method_overhead_ms` | `dart_native_ms - speed`，即 MethodChannel + JPEG 解码开销 |
| `dart_to_py_ms` | Dart → Python DataChannel 回程 + JSON 解析 |
| `speed` / `pre_ms` / `inference_ms` / `post_ms` | 原生插件报告的总耗时与预处理 / 推理 / 后处理分解 |
| `accelerator` | 实际加速后端：`NPU` / `GPU` / `CPU` |

### `src` 支持的形式

| 形式 | 示例 | 说明 |
|---|---|---|
| Flet asset 文件名 | `"yolo26n_int8.tflite"` | 推荐；放在 `assets_dir` 下，由 Flet 解析到设备实际路径 |
| 官方模型 ID | `"yolo26n"` | 首次使用自动下载并缓存，App 无需携带模型 |
| 远程 URL | `"https://.../yolo26n_int8.tflite"` | 自动下载到应用存储 |
| 绝对路径 / `internal://` | `"/data/user/0/.../model.tflite"` | 直接传给原生插件 |

`task` 可显式指定 `detect / segment / semantic / depth / classify / pose / obb`；留空时由模型 metadata 自动推断。

## 常用用法

### 连续帧推理

```python
async def stream(page: ft.Page, yolo: YoloService, frames):
    for jpeg in frames:
        items = await yolo.detect_frame(jpeg)  # 串行 await，充分利用最新帧优先
        print(len(items), yolo.last_stats)
```

### 动态切换阈值与模型 / 后端

```python
await yolo.set_thresholds(confidence_threshold=0.5, iou_threshold=0.45)
await yolo.switch_model("yolo26n_int8.tflite", use_gpu=False)  # 切 CPU 对比
info = await yolo.get_model_info()
```

### 耗时监控

```python
items = await yolo.detect_objects(image)
s = yolo.last_stats
print(f"总 {s['total_ms']:.1f} ms | py→dart {s['py_to_dart_ms']:.1f} "
      f"| dart↔native {s['dart_native_ms']:.1f} (原生 {s['speed']:.1f}, "
      f"{s['accelerator']}) | dart→py {s['dart_to_py_ms']:.1f}")
```

## 性能与调优

真机实测（天玑 9500 / Android 17，`yolo26n_int8.tflite`，640×640，20 帧均值）：

| 后端（均走 Dedicated DataChannel） | 端到端 | 原生耗时分解 |
|---|---|---|
| GPU（默认） | **67.3 ms** | 25.8 ms（pre 4.7 / infer 19.3 / post 1.9） |
| CPU | 104.8 ms | 60.4 ms（pre 4.6 / infer 54.2 / post 1.7） |

#### 通道耗时分解（GPU，末帧采样）

| 段 | 耗时 | 说明 |
|---|---|---|
| Python → Dart（DataChannel） | **0.3 ms** | 二进制 native port 直传，90 KB JPEG |
| Dart ↔ Native（MethodChannel + JPEG 解码） | **52.4 ms** | 含原生 25.8 ms，额外开销 ≈ 26.6 ms |
| Dart → Python（DataChannel + JSON 解析） | **6.2 ms** | 回传检测结果 |
| Python 侧调度 / 结果构造 | ≈ 8 ms | 与 20 帧均值的差 |

**Python ↔ Dart 本身仅约 6.5 ms**，剩余瓶颈是 Dart ↔ Native 的 MethodChannel 往返与 `BitmapFactory.decodeByteArray` JPEG 解码（约 27 ms）。要进一步提速：

1. 使用 `ultralytics_yolo` 的原生 `YOLOView` 相机预览（帧不经过 Python）；
2. 对输入图片做适当缩小/压缩（带宽与精度权衡）；
3. 换用小输入尺寸（如 320/416）重新导出的量化模型。

`use_gpu=True` 默认尝试 NPU → GPU → CPU 阶梯。部分新 SoC（如天玑 9500 + Android 17）的 LiteRT NPU 编译器插件会被系统拒绝，日志出现 `NPU accelerator could not be loaded`，此时自动回退 GPU；骁龙设备可在应用 `pyproject.toml` 的 `[tool.flet.android].gradle_dependencies` 中添加 `com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.5.0` 启用 Hexagon NPU。

## 示例

`examples/yolo_flet_example` 是可直接在真机运行的完整示例（单次检测、连续 20 帧、模型信息、阈值切换、GPU/CPU 性能基准与通道分段耗时）：

```bash
cd examples/yolo_flet_example
uv sync
flet build apk -v
```

## 避坑说明

- **不要传开发机绝对路径**：Android 上必须使用 `assets_dir` 下的文件名或官方模型 ID，否则 `getAssetSource` 会拼出错误路径。
- **不要在扩展模块中使用 `from __future__ import annotations`**：Android Python 3.14 打包环境下会导致 Flet 事件类型解析失败（`tuple index out of range`）。
- **Flet 1.1+ 自动注册服务**：无需 `page.services.append()`；页面更新使用 `page.update()`（1.1.4 无 `update_async()`）。
- **Android 17 / 天玑 9500 的 NPU 回退**：属上游 LiteRT 编译器限制，不影响 GPU/CPU 推理。

## 文档与仓库

`docs/` 目录包含 mkdocs 文档源码。

[GitHub 仓库](https://github.com/yst-one/yolo_flet)
