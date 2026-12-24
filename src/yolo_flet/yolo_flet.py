"""Flet service wrapping the official Ultralytics YOLO Flutter plugin."""

import asyncio
import json
import time
from typing import Any, Optional

import flet as ft

from .types import (
    DetectionResult,
    YoloModelErrorEvent,
    YoloModelLoadEvent,
)

__all__ = ["YoloService", "DetectionResult", "YoloModelLoadEvent", "YoloModelErrorEvent"]

_YOLO_TASKS = ("detect", "segment", "semantic", "depth", "classify", "pose", "obb")


@ft.control("YoloService")  # must match `case "YoloService":` in Dart
class YoloService(ft.Service):
    """YOLO 推理服务，通过 DataChannel 传输相机帧，通过 invokeMethod 传输单图。

    支持 `ultralytics_yolo` 的全部模型来源：
    - Flet assets 中的文件名，例如 `"yolo26n_int8.tflite"`（放在 `assets_dir` 下）
    - 官方模型 ID，例如 `"yolo26n"`（首次使用自动下载并缓存）
    - 远程 URL（`http://` / `https://`）
    - 绝对文件路径或 `internal://` 路径

    Flet 1.1+ 中服务创建后会自动注册到当前 page，无需手动 `page.services.append()`。
    """

    src: str = "yolo26n"
    """模型来源：asset 文件名 / 官方模型 ID / URL / 绝对路径 / internal://"""

    task: Optional[str] = None
    """模型任务：detect / segment / semantic / depth / classify / pose / obb。
    留空则由模型 metadata 自动推断。"""

    use_gpu: bool = True
    """是否允许硬件加速（Android LiteRT NPU→GPU→CPU，iOS Core ML）。"""

    confidence_threshold: float = 0.25
    """置信度阈值（0~1）。"""

    iou_threshold: float = 0.5
    """NMS IoU 阈值（0~1）。"""

    num_items_threshold: int = 30
    """最多返回的检测数量（1~100）。"""

    on_data_channel_open: Optional[ft.EventHandler[ft.DataChannelOpenEvent]] = None
    on_model_load: Optional[ft.EventHandler[YoloModelLoadEvent]] = None
    on_model_error: Optional[ft.EventHandler[YoloModelErrorEvent]] = None

    def init(self):
        self._channel: Optional[ft.DataChannel] = None
        self._channel_ready = asyncio.Event()
        self._pending: dict[bytes, asyncio.Future] = {}
        self._sent_at: dict[bytes, int] = {}
        self._next_id = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.last_stats: dict[str, Any] = {}
        """最近一次推理的耗时分解（含各通道段耗时与原生 pre/infer/post）。"""
        # Set BEFORE super().init(): the service is serialized to Flutter there,
        # and Dart only fires data_channel_open if a handler was registered.
        if self.on_data_channel_open is None:
            self.on_data_channel_open = lambda e: None
        super().init()

    def before_event(self, e):
        if isinstance(e, ft.DataChannelOpenEvent):
            self._loop = asyncio.get_running_loop()
            self._channel = self.get_data_channel(e.channel_id)
            self._channel.on_bytes(self._on_bytes)
            self._channel_ready.set()
        return super().before_event(e)

    def _on_bytes(self, payload: bytes):
        # May be called off the event-loop thread in built apps.
        if len(payload) < 4 or self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._resolve, payload[:4], payload[4:])

    def _resolve(self, request_id: bytes, body: bytes):
        fut = self._pending.pop(request_id, None)
        if fut is None or fut.done():
            return
        try:
            reply = json.loads(body)
        except (ValueError, UnicodeDecodeError) as exc:
            fut.set_exception(RuntimeError(f"Invalid YOLO reply: {exc}"))
            return
        if isinstance(reply, dict) and "error" in reply:
            self._sent_at.pop(request_id, None)
            fut.set_exception(RuntimeError(str(reply["error"])))
            return
        if isinstance(reply, dict) and isinstance(reply.get("stats"), dict):
            stats = dict(reply["stats"])
            sent_us = self._sent_at.pop(request_id, None)
            if sent_us is not None:
                recv_us = time.time_ns() // 1000
                stats["total_ms"] = (recv_us - sent_us) / 1000.0
                dart_recv_us = stats.get("received_at_us")
                if dart_recv_us is not None:
                    stats["py_to_dart_ms"] = (dart_recv_us - sent_us) / 1000.0
                predict_start_us = stats.get("predict_start_us")
                predict_end_us = stats.get("predict_end_us")
                if predict_start_us is not None and predict_end_us is not None:
                    stats["dart_native_ms"] = (
                        predict_end_us - predict_start_us
                    ) / 1000.0
                    speed = stats.get("speed")
                    if speed is not None:
                        stats["method_overhead_ms"] = (
                            stats["dart_native_ms"] - float(speed)
                        )
                if predict_end_us is not None:
                    stats["dart_to_py_ms"] = (recv_us - predict_end_us) / 1000.0
            self.last_stats = stats
        fut.set_result(reply)

    async def _send_frame(self, image: bytes, timeout: float) -> dict[str, Any]:
        if not image:
            raise ValueError("image bytes must not be empty")
        await asyncio.wait_for(self._channel_ready.wait(), timeout)
        self._next_id = (self._next_id + 1) & 0xFFFFFFFF
        request_id = self._next_id.to_bytes(4, "little")
        fut = self._pending[request_id] = asyncio.get_running_loop().create_future()
        try:
            self._sent_at[request_id] = time.time_ns() // 1000
            self._channel.send(request_id + image)
            return await asyncio.wait_for(fut, timeout)
        finally:
            self._pending.pop(request_id, None)
            self._sent_at.pop(request_id, None)

    @staticmethod
    def _parse_boxes(reply: Any) -> list[DetectionResult]:
        if isinstance(reply, dict):
            raw_boxes = reply.get("boxes") or reply.get("detections") or []
        elif isinstance(reply, list):
            raw_boxes = reply
        else:
            raw_boxes = []
        return [DetectionResult.from_dict(box) for box in raw_boxes]

    async def detect_frame(
        self, image: bytes, timeout: float = 30
    ) -> list[DetectionResult]:
        """通过 DataChannel 推理一帧图像（适合相机流，需串行等待每次调用）。"""
        reply = await self._send_frame(image, timeout)
        return self._parse_boxes(reply)

    async def detect_objects(
        self, image: bytes, timeout: float = 30, *, transport: str = "channel"
    ) -> list[DetectionResult]:
        """推理单张图片。

        `transport="channel"`（默认）走二进制 DataChannel，避免 invokeMethod 的
        base64/JSON 编解码开销；`transport="method"` 走传统 invokeMethod。
        """
        if not image:
            raise ValueError("image bytes must not be empty")
        if transport == "channel":
            reply = await self._send_frame(image, timeout)
        elif transport == "method":
            reply = await self._invoke_method(
                "detectObjects", {"image_bytes": image}, timeout=timeout
            )
            if isinstance(reply, dict) and isinstance(reply.get("stats"), dict):
                self.last_stats = reply["stats"]
        else:
            raise ValueError(f"Unsupported transport: {transport}")
        return self._parse_boxes(reply)

    async def load_model(self, timeout: float = 120) -> dict[str, Any]:
        """等待模型加载完成，返回 `{"loaded": True, "src": ..., "task": ...}`。"""
        return await self._invoke_method("loadModel", timeout=timeout)

    async def switch_model(
        self,
        src: str,
        task: Optional[str] = None,
        *,
        use_gpu: Optional[bool] = None,
        timeout: float = 120,
    ) -> dict[str, Any]:
        """运行时切换模型；支持 asset 名、官方模型 ID、URL 或绝对路径。"""
        if task is not None and task not in _YOLO_TASKS:
            raise ValueError(f"Unsupported task: {task}")
        reply = await self._invoke_method(
            "switchModel",
            {"src": src, "task": task, "use_gpu": use_gpu},
            timeout=timeout,
        )
        self.src = src
        self.task = task
        if use_gpu is not None:
            self.use_gpu = use_gpu
        self.update()  # 同步属性到 Dart，避免下一次页面更新时回退到旧模型
        return reply

    async def set_thresholds(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        num_items_threshold: Optional[int] = None,
    ) -> None:
        """动态调整置信度 / IoU / 最大检测数量。"""
        args: dict[str, Any] = {}
        if confidence_threshold is not None:
            if not 0.0 <= confidence_threshold <= 1.0:
                raise ValueError("confidence_threshold must be in [0, 1]")
            self.confidence_threshold = confidence_threshold
            args["confidence_threshold"] = confidence_threshold
        if iou_threshold is not None:
            if not 0.0 <= iou_threshold <= 1.0:
                raise ValueError("iou_threshold must be in [0, 1]")
            self.iou_threshold = iou_threshold
            args["iou_threshold"] = iou_threshold
        if num_items_threshold is not None:
            if not 1 <= num_items_threshold <= 100:
                raise ValueError("num_items_threshold must be in [1, 100]")
            self.num_items_threshold = num_items_threshold
            args["num_items_threshold"] = num_items_threshold
        if args:
            await self._invoke_method("setThresholds", args)
            self.update()

    async def get_model_info(self, timeout: float = 30) -> dict[str, Any]:
        """查询模型加载状态与解析后的任务类型。"""
        return await self._invoke_method("getModelInfo", timeout=timeout)

    def close(self):
        """释放 Python 侧等待中的请求（通常在页面关闭时调用）。"""
        err = RuntimeError("YoloService closed")
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(err)
        self._pending.clear()
        self._channel_ready.clear()
