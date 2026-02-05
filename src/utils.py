# Cursor/AI Prompt: 提供法条沿革项目通用工具：日志、时间戳、目录创建、原子写JSON、中文数字转整数、文本规范化/相似度规范化。注释中文，避免外部副作用。

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Tuple


def log(msg: str) -> None:
    """打印清晰控制台日志（统一前缀，便于grep）。"""
    print(f"[law-evo] {msg}")


def now_timestamp() -> str:
    """返回输出目录用时间戳（到秒）。"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json_atomic(path: Path, data: Any) -> None:
    """原子写入 JSON：先写 .tmp 再替换，减少中断时损坏概率。"""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def cn_to_int(s: str) -> int:
    """将中文数字（含〇/零）或纯数字字符串转为整数。"""
    if not s:
        return -1
    if re.fullmatch(r"\d+", s):
        return int(s)
    result = 0
    section = 0
    number = 0
    for ch in s:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if unit == 10000:
                section = (section + number) * unit
                result += section
                section = 0
                number = 0
            else:
                if number == 0:
                    number = 1
                section += number * unit
                number = 0
    return result + section + number


def article_id_to_sort_key(article_id: str) -> Tuple[int, int]:
    """
    将 “第十二条” / “第十二条之二” 转成可排序 key。
    - 主序号：十二 -> 12
    - 之二：作为次序号 2（没有则为0）
    """
    m = re.search(r"第([一二三四五六七八九十百千万〇零\d]+)条(?:之([一二三四五六七八九十〇零\d]+))?", article_id)
    if not m:
        return (10**9, 0)
    main = cn_to_int(m.group(1))
    sub = cn_to_int(m.group(2)) if m.group(2) else 0
    return (main, sub)


def normalize_text_basic(text: str) -> str:
    """通用清洗：统一换行、去多余空白。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_similarity(text: str) -> str:
    """用于相似度计算的规范化：去空白与常见标点差异，保留中文内容主体。"""
    t = normalize_text_basic(text)
    t = re.sub(r"\s+", "", t)
    # 轻度去标点（保留括号内容的字面影响较小，便于匹配）
    t = re.sub(r"[，。；：、,.!！?？“”\"'‘’（）()\[\]【】]", "", t)
    return t


