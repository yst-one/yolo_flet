"""Flet + Ultralytics YOLO 真机验证示例。"""

import asyncio
import time
from pathlib import Path

import flet as ft

from yolo_flet import YoloService, YoloModelLoadEvent, YoloModelErrorEvent

ASSETS_DIR = Path(__file__).parent / "assets"
MODEL_ASSET = "yolo26n_int8.tflite"
IMAGE_ASSET = "test.jpg"


async def main(page: ft.Page):
    page.title = "YOLO Flet Demo"
    page.padding = 20

    status = ft.Text("模型加载中...", size=16, weight=ft.FontWeight.BOLD)
    progress = ft.ProgressRing(width=20, height=20, stroke_width=2)
    info = ft.Text("", size=13, color=ft.Colors.GREY_700)
    result = ft.Text("点击按钮开始推理", size=13)
    stats = ft.Text("", size=13)

    async def on_model_load(e: YoloModelLoadEvent):
        status.value = f"模型已加载: {e.src} ({e.task or 'auto'})"
        progress.visible = False
        page.update()

    async def on_model_error(e: YoloModelErrorEvent):
        status.value = f"模型加载失败: {e.error}"
        progress.visible = False
        page.update()

    # Flet 1.1+ 自动注册服务到 page，无需 page.services.append()
    yolo = YoloService(
        src=MODEL_ASSET,
        confidence_threshold=0.25,
        iou_threshold=0.5,
        on_model_load=on_model_load,
        on_model_error=on_model_error,
    )

    def load_image() -> bytes:
        return (ASSETS_DIR / IMAGE_ASSET).read_bytes()

    def format_detections(items) -> str:
        if not items:
            return "未检测到目标"
        lines = [
            f"{d.class_name} {d.confidence:.2f} "
            f"[{d.x1:.0f},{d.y1:.0f},{d.x2:.0f},{d.y2:.0f}] "
            f"norm=[{d.x1_norm:.2f},{d.y1_norm:.2f},{d.x2_norm:.2f},{d.y2_norm:.2f}]"
            for d in items[:10]
        ]
        return f"检测到 {len(items)} 个目标:\n" + "\n".join(lines)

    async def detect_once(_):
        try:
            start = time.perf_counter()
            items = await yolo.detect_objects(load_image())
            elapsed = (time.perf_counter() - start) * 1000
            result.value = format_detections(items)
            stats.value = f"detect_objects 耗时: {elapsed:.1f} ms"
        except Exception as exc:
            result.value = f"推理失败: {exc}"
            stats.value = ""
        page.update()

    async def detect_loop(_):
        try:
            image = load_image()
            total = 0.0
            count = 20
            last = []
            for i in range(count):
                start = time.perf_counter()
                last = await yolo.detect_frame(image)
                total += (time.perf_counter() - start) * 1000
                stats.value = f"detect_frame {i + 1}/{count} · 平均 {total / (i + 1):.1f} ms"
                page.update()
                await asyncio.sleep(0.001)
            result.value = format_detections(last)
        except Exception as exc:
            result.value = f"连续推理失败: {exc}"
        page.update()

    async def show_info(_):
        try:
            info.value = str(await yolo.get_model_info())
        except Exception as exc:
            info.value = f"查询失败: {exc}"
        page.update()

    async def toggle_threshold(_):
        try:
            target = 0.5 if yolo.confidence_threshold < 0.5 else 0.25
            await yolo.set_thresholds(confidence_threshold=target)
            info.value = f"阈值已设为 {target}: {await yolo.get_model_info()}"
        except Exception as exc:
            info.value = f"设置阈值失败: {exc}"
        page.update()

    async def benchmark(_):
        btn_bench.disabled = True
        page.update()
        lines = []
        try:
            image = load_image()
            for use_gpu in (True, False):
                label = "GPU" if use_gpu else "CPU"
                await yolo.switch_model(MODEL_ASSET, use_gpu=use_gpu)
                for transport in ("channel", "method"):
                    for _ in range(3):  # 预热
                        await yolo.detect_objects(image, transport=transport)
                    n = 20
                    start = time.perf_counter()
                    for _ in range(n):
                        items = await yolo.detect_objects(image, transport=transport)
                    avg = (time.perf_counter() - start) * 1000 / n
                    s = yolo.last_stats or {}
                    native = ""
                    if s:
                        native = (
                            f" · py→dart {float(s.get('py_to_dart_ms') or 0):.1f}"
                            f" / method {float(s.get('dart_native_ms') or 0):.1f}"
                            f" (原生 {float(s.get('speed') or 0):.1f}: "
                            f"pre {float(s.get('pre_ms') or 0):.1f} / "
                            f"infer {float(s.get('inference_ms') or 0):.1f} / "
                            f"post {float(s.get('post_ms') or 0):.1f}, "
                            f"{s.get('accelerator') or '?'})"
                            f" / dart→py {float(s.get('dart_to_py_ms') or 0):.1f}"
                        )
                    lines.append(f"{label} + {transport}: {avg:.1f} ms ({len(items)} 目标){native}")
                    stats.value = "\n".join(lines)
                    page.update()
        except Exception as exc:
            lines.append(f"基准失败: {exc}")
            stats.value = "\n".join(lines)
        finally:
            try:
                await yolo.switch_model(MODEL_ASSET, use_gpu=True)
            except Exception:
                pass
            btn_bench.disabled = False
            page.update()

    btn_bench = ft.Button(content="性能基准", on_click=benchmark)

    page.add(
        ft.Row([status, progress], spacing=10),
        ft.Row(
            [
                ft.Button(content="单次检测", on_click=detect_once),
                ft.Button(content="连续检测 20 帧", on_click=detect_loop),
                ft.Button(content="模型信息", on_click=show_info),
                ft.Button(content="切换阈值", on_click=toggle_threshold),
                btn_bench,
            ],
            wrap=True,
            spacing=10,
        ),
        stats,
        result,
        info,
    )


ft.run(main, assets_dir="assets")
