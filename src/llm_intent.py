# Cursor/AI Prompt: AI智能分析模块：使用 OpenAI 兼容接口（base_url=https://yunwu.ai/v1, endpoint=/chat/completions, model=gemini-3-pro-preview）对法条相邻版本对比进行“修改意图”分析，严格要求输出JSON；API Key 通过 input() 输入；提供JSON抽取、Pydantic校验、重试与容错；支持从 Output3 构建任务并把 checkpoint 结果注入生成 Output4。注释中文。

from __future__ import annotations

import json
import time
from typing import List, Optional

from pydantic import ValidationError

from .checkpoint import IntentCheckpoint
from .models import (
    EvolutionUnit,
    EvolutionUnitWithIntent,
    IntentResult,
    Output2Explanations,
    TransitionTask,
    TransitionWithIntent,
)
from .utils import normalize_for_similarity, log


SYSTEM_PROMPT = """你是一个精通中国法律的立法专家。请对比以下法条的【旧版本】和【新版本】，并结合【立法说明】（如果有），分析修改意图。

请严格以 JSON 格式输出，不要包含 Markdown 格式符，字段如下：
{
  "change_type": "措辞修改" | "实质内容增减" | "合法性调整" | "目的重大改变" | "无变化/新增",
  "analysis": "详细分析文本，指出具体删改了什么，如果是合法性调整，请指出是为了控制合法性还是放宽要求。",
  "classification": "共识法条" | "分歧法条",
  "reasoning": "判断分类的理由"
}

判定标准：
- 共识法条：内容高度稳定，仅做语言润色，或不太可能存在可行性问题的条款。
- 分歧法条：内容存在实质性变动，反映了立法过程中的博弈或不确定性。
"""


def _format_text(old_text: str, new_text: str, explanation: str) -> str:
    old_show = old_text.strip() if old_text.strip() else "（本版本无对应条文，视为新增/空）"
    new_show = new_text.strip() if new_text.strip() else "（本版本无对应条文，视为删除/空）"
    exp_show = explanation.strip() if explanation.strip() else "（无）"
    return f"""【旧版本】
{old_show}

【新版本】
{new_show}

【立法说明】
{exp_show}

请仅输出 JSON："""


def _extract_json_obj(text: str) -> dict:
    """从模型输出中提取JSON对象（兜底：截取首尾花括号）。"""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
    raise ValueError("LLM 输出不是合法JSON")


def _deterministic_no_change() -> IntentResult:
    """内容完全一致时无需调用LLM，直接生成稳定结果。"""
    return IntentResult(
        change_type="无变化/新增",
        analysis="对比发现旧版本与新版本条文内容无实质差异（可能仅存在格式或换行差异）。",
        classification="共识法条",
        reasoning="文本高度一致，属于稳定条款，无明显立法博弈或不确定性迹象。",
    )


def _format_articles_block(articles: List[dict] | List[object]) -> str:
    """
    将一个版本内可能的多条（拆分/合并）法条格式化为可读文本。
    输入可为 ArticleSnapshot 或 dict，需包含 id/content。
    """
    parts = []
    for a in articles:
        if isinstance(a, dict):
            aid = a.get("id", "")
            c = a.get("content", "")
        else:
            aid = getattr(a, "id", "")
            c = getattr(a, "content", "")
        parts.append(f"{aid}：{c}".strip())
    return "\n\n".join(parts).strip()


def build_transitions_for_unit(
    unit: EvolutionUnit, versions: List[str], output2: Output2Explanations
) -> List[TransitionTask]:
    """
    将 Output3 的一个 unit 拆成相邻版本任务列表。
    注意：即便某相邻版本内容一致，也会生成任务；分析时会做“无变化”短路。
    """
    tasks: List[TransitionTask] = []
    for i in range(len(versions) - 1):
        from_v = versions[i]
        to_v = versions[i + 1]
        old_articles = unit.timeline.get(from_v, [])
        new_articles = unit.timeline.get(to_v, [])
        if not old_articles and not new_articles:
            continue

        old_text = _format_articles_block(old_articles)
        new_text = _format_articles_block(new_articles)

        # 立法说明：优先采用“新版本”的说明（更贴近该次修改动机）
        exp = output2.get_by_version(to_v) or output2.get_by_version(from_v)

        task_key = f"{unit.unit_id}:{from_v}->{to_v}"
        tasks.append(
            TransitionTask(
                task_key=task_key,
                unit_id=unit.unit_id,
                from_version=from_v,
                to_version=to_v,
                old_text=old_text,
                new_text=new_text,
                legislative_explanation=exp,
            )
        )
    return tasks


class IntentAnalyzer:
    """LLM意图分析客户端封装（OpenAI兼容接口）。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://yunwu.ai/v1",
        model: str = "gemini-3-pro-preview",
        max_retries: int = 2,
        sleep_sec: float = 0.5,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.max_retries = max_retries
        self.sleep_sec = sleep_sec

        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("未安装 openai 依赖，请先 pip install openai") from exc

        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def analyze_transition(self, task: TransitionTask) -> IntentResult:
        """对一个相邻版本对比任务进行意图分析（返回已校验的 IntentResult）。"""
        # 短路：完全一致则不调用LLM
        if normalize_for_similarity(task.old_text) == normalize_for_similarity(task.new_text) and task.old_text and task.new_text:
            return _deterministic_no_change()

        user_prompt = _format_text(task.old_text, task.new_text, task.legislative_explanation)
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.2,
                )
                content = resp.choices[0].message.content or ""
                obj = _extract_json_obj(content)
                result = IntentResult.model_validate(obj)
                # 轻度限速：避免触发平台限制
                if self.sleep_sec:
                    time.sleep(self.sleep_sec)
                return result
            except (ValueError, ValidationError, Exception) as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 + attempt)
                    continue

        # 最终失败：返回一个带 error 的结果，保证输出结构不断裂
        return IntentResult(
            change_type="实质内容增减",
            analysis="模型输出解析/校验失败，无法可靠判断修改意图。建议人工复核。",
            classification="分歧法条",
            reasoning="系统未能获得可信的结构化JSON输出。",
            error=str(last_err),
            raw_text=None,
        )

    def inject_unit_results(
        self,
        unit: EvolutionUnit,
        versions: List[str],
        output2: Output2Explanations,
        ckpt: IntentCheckpoint,
    ) -> EvolutionUnitWithIntent:
        """把 checkpoint 中的 intent_result 注入 unit，形成 Output4 unit。"""
        transitions_with_intent: List[TransitionWithIntent] = []
        for t in build_transitions_for_unit(unit, versions, output2):
            raw = ckpt.get(t.task_key)
            intent: Optional[IntentResult] = None
            if raw is not None:
                try:
                    intent = IntentResult.model_validate(raw)
                except Exception:
                    intent = None
            else:
                # 如果未跑AI但内容一致，也给一个确定结果（便于后续展示）
                if normalize_for_similarity(t.old_text) == normalize_for_similarity(t.new_text) and t.old_text and t.new_text:
                    intent = _deterministic_no_change()

            transitions_with_intent.append(
                TransitionWithIntent(
                    from_version=t.from_version,
                    to_version=t.to_version,
                    old_text=t.old_text,
                    new_text=t.new_text,
                    legislative_explanation=t.legislative_explanation,
                    intent_result=intent,
                )
            )

        return EvolutionUnitWithIntent(**unit.model_dump(), transitions_with_intent=transitions_with_intent)


