"""Value types for the Flet YOLO extension."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import flet as ft

if TYPE_CHECKING:
    from .yolo_flet import YoloService  # noqa: F401

__all__ = [
    "DetectionResult",
    "YoloModelLoadEvent",
    "YoloModelErrorEvent",
]


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _first(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


@ft.value
class DetectionResult:
    """单个目标检测结果（像素坐标与归一化坐标）。"""

    x1: float = 0.0
    """左上角 x 坐标（原始像素）"""

    y1: float = 0.0
    """左上角 y 坐标（原始像素）"""

    x2: float = 0.0
    """右下角 x 坐标（原始像素）"""

    y2: float = 0.0
    """右下角 y 坐标（原始像素）"""

    x1_norm: float = 0.0
    """左上角 x 坐标（归一化 0~1）"""

    y1_norm: float = 0.0
    """左上角 y 坐标（归一化 0~1）"""

    x2_norm: float = 0.0
    """右下角 x 坐标（归一化 0~1）"""

    y2_norm: float = 0.0
    """右下角 y 坐标（归一化 0~1）"""

    class_: str = ""
    """类别名称（class 是 Python 关键字，故用 class_）"""

    class_name: str = ""
    """类别名称"""

    confidence: float = 0.0
    """置信度（0~1）"""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectionResult":
        """从 Dart 返回的 box/detection 字典构造，兼容多种字段命名。"""
        if not isinstance(data, dict):
            return cls()

        box = data.get("boundingBox")
        if not isinstance(box, dict):
            box = {}
        norm = data.get("normalizedBox")
        if not isinstance(norm, dict):
            norm = {}

        x1 = _num(_first(data, "x1", "left", default=box.get("left", 0.0)))
        y1 = _num(_first(data, "y1", "top", default=box.get("top", 0.0)))
        x2 = _num(_first(data, "x2", "right", default=box.get("right", 0.0)))
        y2 = _num(_first(data, "y2", "bottom", default=box.get("bottom", 0.0)))

        x1n = _num(
            _first(
                data,
                "x1_norm",
                "x1Norm",
                default=norm.get("left", data.get("x1n", 0.0)),
            )
        )
        y1n = _num(
            _first(
                data,
                "y1_norm",
                "y1Norm",
                default=norm.get("top", data.get("y1n", 0.0)),
            )
        )
        x2n = _num(
            _first(
                data,
                "x2_norm",
                "x2Norm",
                default=norm.get("right", data.get("x2n", 0.0)),
            )
        )
        y2n = _num(
            _first(
                data,
                "y2_norm",
                "y2Norm",
                default=norm.get("bottom", data.get("y2n", 0.0)),
            )
        )

        class_name = str(
            _first(
                data,
                "class_name",
                "className",
                "class",
                "label",
                "name",
                default="",
            )
        )

        return cls(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            x1_norm=x1n,
            y1_norm=y1n,
            x2_norm=x2n,
            y2_norm=y2n,
            class_=class_name,
            class_name=class_name,
            confidence=_num(_first(data, "confidence", "conf", "score", default=0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "x1_norm": self.x1_norm,
            "y1_norm": self.y1_norm,
            "x2_norm": self.x2_norm,
            "y2_norm": self.y2_norm,
            "class_": self.class_,
            "class_name": self.class_name,
            "confidence": self.confidence,
        }


@dataclass
class YoloModelLoadEvent(ft.Event["YoloService"]):
    """模型加载成功时触发。"""

    src: str = ""
    task: Optional[str] = None


@dataclass
class YoloModelErrorEvent(ft.Event["YoloService"]):
    """模型加载失败时触发。"""

    src: str = ""
    error: str = ""
