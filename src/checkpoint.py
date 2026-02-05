# Cursor/AI Prompt: 实现AI意图分析阶段的断点续传：每N条原子写入 temp/intent_checkpoint.json；启动检测并支持清空/恢复；数据结构为 task_key -> result_json。

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .utils import write_json_atomic


class IntentCheckpoint:
    """意图分析 checkpoint（简单、可读、可恢复）。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: Dict[str, Any] = {}

    def load(self) -> None:
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.data = {}
        except Exception:
            # 文件损坏时，不直接抛错：让用户可手动处理；这里先当作空。
            self.data = {}

    def save(self) -> None:
        write_json_atomic(self.path, self.data)

    def clear(self) -> None:
        self.data = {}

    def has_any(self) -> bool:
        return bool(self.data)

    def has(self, key: str) -> bool:
        return key in self.data

    def get(self, key: str) -> Optional[Any]:
        return self.data.get(key)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


