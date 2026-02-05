# Cursor/AI Prompt: 定义“法条历史沿革对比与智能分析”项目的数据结构（Pydantic v2）：版本法条、立法说明、演变单元、AI意图分析任务与结果。保证输出JSON稳定，字段中文注释用 docstring/注释表达。

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class Article(BaseModel):
    """法条（粒度：第X条）。"""

    id: str = Field(..., description="法条编号，例如：第1条/第十二条之二")
    content: str = Field(..., description="法条正文（已清洗）")


class VersionArticles(BaseModel):
    """某一版本的法条集合（Output1 单元）。"""

    version: str
    articles: List[Article]
    source_files: List[str] = Field(default_factory=list, description="来源PDF文件名")
    meta: Dict[str, Any] = Field(default_factory=dict, description="ETL过程元信息/告警")


class Output1Articles(BaseModel):
    """Output 1：逐版本法条集合。"""

    versions: List[VersionArticles]


class VersionExplanation(BaseModel):
    """某一版本的立法说明（Output2 单元）。"""

    version: str
    explanation: str = ""
    source_files: List[str] = Field(default_factory=list)
    meta: Dict[str, Any] = Field(default_factory=dict)


class Output2Explanations(BaseModel):
    """Output 2：逐版本立法说明集合。"""

    versions: List[VersionExplanation]

    def get_by_version(self, version: str) -> str:
        for v in self.versions:
            if v.version == version:
                return v.explanation or ""
        return ""


class ETLOutput(BaseModel):
    """模块一输出：Output1+Output2。"""

    output1: Output1Articles
    output2: Output2Explanations
    meta: Dict[str, Any] = Field(default_factory=dict)


class ArticleSnapshot(BaseModel):
    """演变单元在某一版本中的法条快照（可能多条，用于拆分/合并）。"""

    id: str
    content: str


class MatchLink(BaseModel):
    """相邻版本之间的匹配连边（用于解释拆分/合并）。"""

    from_id: str
    to_id: str
    score: float


class VersionTransitionSummary(BaseModel):
    """某个演变单元在相邻版本间的匹配摘要。"""

    from_version: str
    to_version: str
    links: List[MatchLink] = Field(default_factory=list)


class EvolutionUnit(BaseModel):
    """Output3 核心单元：描述一个“法条前世今生”的聚合单元。"""

    unit_id: str
    born_version: str
    born_order_key: List[int] = Field(
        ..., description="出生版本的排序key，形如 [主条号, 之条号]"
    )
    survives_to_last: bool
    death_version: Optional[str] = Field(
        default=None, description="若未保留到最终版，则为首次缺失的版本名"
    )
    timeline: Dict[str, List[ArticleSnapshot]] = Field(
        default_factory=dict, description="version -> articles(list)"
    )
    transitions: List[VersionTransitionSummary] = Field(default_factory=list)


class EvolutionOutput(BaseModel):
    """Output3：演变单元列表（已排序）。"""

    versions: List[str]
    units: List[EvolutionUnit]


IntentChangeType = Literal[
    "措辞修改",
    "实质内容增减",
    "合法性调整",
    "目的重大改变",
    "无变化/新增",
]

IntentClassification = Literal["共识法条", "分歧法条"]


class IntentResult(BaseModel):
    """LLM 修改意图分析结果（严格JSON）。"""

    change_type: IntentChangeType
    analysis: str
    classification: IntentClassification
    reasoning: str

    # 允许我们在保存时附加错误信息（不影响主字段的严格性）
    error: Optional[str] = None
    raw_text: Optional[str] = None


class TransitionTask(BaseModel):
    """AI分析的最小任务：某演变单元的相邻版本 old->new 对比。"""

    task_key: str
    unit_id: str
    from_version: str
    to_version: str
    old_text: str
    new_text: str
    legislative_explanation: str = ""


class TransitionWithIntent(BaseModel):
    """Output4：带意图分析结果的相邻版本对比。"""

    from_version: str
    to_version: str
    old_text: str
    new_text: str
    legislative_explanation: str = ""
    intent_result: Optional[IntentResult] = None


class EvolutionUnitWithIntent(EvolutionUnit):
    """Output4 单元：在 Output3 基础上注入 transitions_with_intent。"""

    transitions_with_intent: List[TransitionWithIntent] = Field(default_factory=list)


class IntentedEvolutionOutput(BaseModel):
    """Output4：Output3结构 + AI分析注入结果。"""

    versions: List[str]
    units: List[EvolutionUnitWithIntent]
    meta: Dict[str, Any] = Field(default_factory=dict)


