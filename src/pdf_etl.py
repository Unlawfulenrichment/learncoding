# Cursor/AI Prompt: PDF Parsing & ETL：读取 input/城市副中心条例/ 多版本PDF，使用 pdfplumber 提取文本；根据文件名与“起草说明/说明/关于...的说明”等锚点将正文与立法说明分离；用正则抽取“第X条”法条并清洗；输出 Output1(法条集合) 与 Output2(立法说明集合)。tqdm 进度条，中文注释，健壮容错。

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
from tqdm import tqdm

from .models import Article, Output1Articles, Output2Explanations, VersionArticles, VersionExplanation
from .utils import normalize_text_basic, log


ARTICLE_TITLE_RE = re.compile(
    r"(第[一二三四五六七八九十百千万〇零0-9]+条(?:之[一二三四五六七八九十〇零0-9]+)?)"
)


EXPLAIN_HEADING_RE = re.compile(
    r"^\s*(起草说明|立法说明|关于.+?的说明|说明)\s*$"
)


def _extract_text_from_pdf(pdf_path: Path) -> str:
    """从PDF提取文本；若页面无文本则跳过该页。"""
    texts: List[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in tqdm(pdf.pages, desc=f"解析PDF: {pdf_path.name}", leave=False):
            try:
                t = page.extract_text() or ""
            except Exception:
                t = ""
            if t:
                texts.append(t)
    return normalize_text_basic("\n\n".join(texts))


def _is_explanation_only_file(name: str) -> bool:
    """根据文件名判断是否是“纯说明PDF”（高置信）。"""
    # 1版-起草说明.pdf 这类明显是说明
    if "起草说明" in name:
        return True
    # 如果仅包含“说明”且不包含“稿/条例/草案”等，通常是说明
    if "说明" in name and ("稿" not in name and "条例" not in name and "草案" not in name):
        return True
    return False


def _is_mixed_file(name: str) -> bool:
    """根据文件名判断是否可能“正文+说明混合”。"""
    return ("说明" in name) and ("及" in name or "与" in name)


def _split_law_and_explanation(text: str) -> Tuple[str, str, Dict[str, Any]]:
    """
    通过“说明”类标题锚点切分正文/说明。
    设计目标：宁可不切，也不要误切。
    """
    meta: Dict[str, Any] = {"split": False, "reason": "", "anchor": None}
    if not text:
        return "", "", meta

    lines = [ln.strip() for ln in text.split("\n")]

    # 为避免“说明”作为普通词误触发，要求：整行匹配说明标题
    anchor_idx: Optional[int] = None
    for i, ln in enumerate(lines):
        if EXPLAIN_HEADING_RE.match(ln):
            # 进一步约束：标题出现在后半段更可信（如“正文在前、说明在后”）
            if i >= int(len(lines) * 0.15):
                anchor_idx = i
                break

    if anchor_idx is None:
        # 兜底：尝试寻找“起草说明”在文本中的首次出现位置（更强锚点）
        strong = text.find("起草说明")
        if strong != -1 and strong >= int(len(text) * 0.15):
            law = text[:strong].strip()
            exp = text[strong:].strip()
            meta.update({"split": True, "reason": "strong_keyword", "anchor": "起草说明"})
            return law, exp, meta
        return text, "", meta

    law = "\n".join(lines[:anchor_idx]).strip()
    exp = "\n".join(lines[anchor_idx:]).strip()
    # 最低限度的可信度判断：正文部分应当出现至少一个“第X条”
    if not ARTICLE_TITLE_RE.search(law):
        return text, "", meta

    meta.update({"split": True, "reason": "heading_line", "anchor": lines[anchor_idx]})
    return law, exp, meta


def _merge_broken_lines(text: str) -> str:
    """
    合并PDF换行造成的断句：如果上一行不以强标点结尾，则与下一行拼接。
    同时尽量保留（ 一 ）等枚举结构的换行。
    """
    if not text:
        return ""
    lines = [ln.rstrip() for ln in text.split("\n")]
    out: List[str] = []
    strong_end = ("。", "；", "：", "！", "？", "）", "》", "」", "”")
    enum_start = re.compile(r"^\s*（[一二三四五六七八九十]+）")

    for ln in lines:
        if not ln:
            # 空行直接保留（段落）
            out.append("")
            continue
        if not out:
            out.append(ln.strip())
            continue
        prev = out[-1]
        if prev == "":
            out[-1] = ln.strip()
            continue
        if enum_start.match(ln):
            out.append(ln.strip())
            continue
        if prev.endswith(strong_end):
            out.append(ln.strip())
        else:
            out[-1] = prev + ln.strip()

    merged = "\n".join(out)
    # 确保枚举前有换行（即便被拼接了）
    merged = re.sub(r"(?<!\n)(（[一二三四五六七八九十]+）)", r"\n\1", merged)
    return normalize_text_basic(merged)


def extract_articles(law_text: str) -> List[Article]:
    """从正文中抽取“第X条”法条。"""
    law_text = normalize_text_basic(law_text)
    if not law_text:
        return []
    matches = list(ARTICLE_TITLE_RE.finditer(law_text))
    if not matches:
        return []

    articles: List[Article] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(law_text)
        raw = law_text[start:end].strip()
        title = m.group(1)
        body = law_text[m.end() : end].strip()
        body = _merge_broken_lines(body)
        # 进一步去掉可能混入的目录/章标题等：太激进会误伤，这里只做轻度清洗
        articles.append(Article(id=title, content=body))
    return articles


@dataclass(frozen=True)
class _PdfItem:
    version: str
    version_num: int
    path: Path


def _parse_version_from_filename(name: str) -> Optional[Tuple[str, int]]:
    m = re.match(r"^(\d+)版", name)
    if not m:
        return None
    num = int(m.group(1))
    return (f"{num}版", num)


def parse_versions_from_pdf_dir(input_dir: Path) -> Dict[str, Any]:
    """
    读取目录下所有PDF，按版本聚合并输出 ETL JSON（未写文件）。
    返回 dict，便于直接被 Pydantic validate。
    """
    pdfs = sorted(input_dir.glob("*.pdf"))
    items: List[_PdfItem] = []
    for p in pdfs:
        v = _parse_version_from_filename(p.name)
        if not v:
            continue
        version, num = v
        items.append(_PdfItem(version=version, version_num=num, path=p))

    if not items:
        raise ValueError(f"目录中未发现以“1版/2版...”开头的PDF: {input_dir}")

    # 按版本号排序并分组
    items.sort(key=lambda x: (x.version_num, x.path.name))
    versions_order = sorted({it.version_num for it in items})
    num_to_version = {it.version_num: it.version for it in items}

    output1_versions: List[VersionArticles] = []
    output2_versions: List[VersionExplanation] = []

    for vn in versions_order:
        version = num_to_version[vn]
        files = [it.path for it in items if it.version_num == vn]
        law_texts: List[str] = []
        exp_texts: List[str] = []
        meta: Dict[str, Any] = {"splits": [], "warnings": []}

        for f in files:
            text = _extract_text_from_pdf(f)
            if not text:
                meta["warnings"].append({"file": f.name, "warning": "empty_text"})
                continue

            if _is_explanation_only_file(f.name):
                exp_texts.append(text)
                meta["splits"].append({"file": f.name, "mode": "explanation_only"})
                continue

            if _is_mixed_file(f.name):
                law, exp, split_meta = _split_law_and_explanation(text)
                law_texts.append(law)
                if exp:
                    exp_texts.append(exp)
                meta["splits"].append({"file": f.name, "mode": "mixed", **split_meta})
                continue

            # 普通正文PDF
            law_texts.append(text)
            meta["splits"].append({"file": f.name, "mode": "law_only"})

        law_all = normalize_text_basic("\n\n".join([t for t in law_texts if t]))
        exp_all = normalize_text_basic("\n\n".join([t for t in exp_texts if t]))

        articles = extract_articles(law_all)
        if not articles:
            meta["warnings"].append({"version": version, "warning": "no_articles_found"})
            log(f"告警：{version} 未抽取到法条（可能是扫描版/OCR缺失/格式异常）。")

        output1_versions.append(
            VersionArticles(
                version=version,
                articles=articles,
                source_files=[f.name for f in files],
                meta=meta,
            )
        )
        output2_versions.append(
            VersionExplanation(
                version=version,
                explanation=exp_all,
                source_files=[f.name for f in files if "说明" in f.name],
                meta={"length": len(exp_all)},
            )
        )

    out1 = Output1Articles(versions=output1_versions)
    out2 = Output2Explanations(versions=output2_versions)

    return {
        "output1": out1.model_dump(),
        "output2": out2.model_dump(),
        "meta": {"input_dir": str(input_dir), "pdf_count": len(items)},
    }


