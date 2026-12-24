# yolo-flet

在 Flet 应用中直接调用 [Ultralytics YOLO Flutter 官方插件](https://pub.dev/packages/ultralytics_yolo) 的推理服务，支持 Android / iOS。

- 最新版本：`flet>=1.1.4` + `ultralytics_yolo ^0.9.9`（Flutter >= 3.47.0 / Dart >= 3.13.0）
- 两种推理通道：DataChannel 高速相机帧（`detect_frame`）、常规 invokeMethod 单图（`detect_objects`）
- 返回强类型 `DetectionResult`（像素坐标 + 归一化坐标 + 类别 + 置信度）
- 支持官方模型 ID、Flet assets、本地绝对路径、`internal://`、远程 URL，支持运行时切换模型与动态调整阈值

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
| `await detect_objects(image, timeout=30) -> list[DetectionResult]` | 单图推理（invokeMethod） |
| `await detect_frame(image, timeout=30) -> list[DetectionResult]` | 单帧推理（DataChannel，适合相机流，需串行 await） |
| `await load_model(timeout=120) -> dict` | 等待模型加载完成，返回 `{"loaded", "src", "task"}` |
| `await switch_model(src, task=None, timeout=120) -> dict` | 运行时切换模型 |
| `await set_thresholds(confidence_threshold=None, iou_threshold=None, num_items_threshold=None)` | 动态调整阈值 |
| `await get_model_info() -> dict` | 查询加载状态、任务类型、阈值 |
| `on_model_load` / `on_model_error` | 模型加载成功 / 失败事件 |
| `close()` | 释放等待中的请求 |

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

`examples/yolo_flet_example` 是可直接在真机运行的完整示例（单次检测、连续帧检测、模型信息）：

```bash
cd examples/yolo_flet_example
uv sync
flet build apk -v
```

## 文档

`docs/` 目录包含 mkdocs 文档源码。

[GitHub 仓库](https://github.com/yst-one/yolo_flet)
