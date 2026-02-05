# Cursor/AI Prompt: The Evolution Engine：连续版本之间用 difflib.SequenceMatcher 计算相似度，构建匹配连边；允许 1:N / N:1 拆分合并，通过并查集聚合为演变单元；计算 born/death/survive 等属性并按规则排序输出 Output3。中文注释、健壮性优先。

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Tuple

from tqdm import tqdm

from .models import (
    ArticleSnapshot,
    EvolutionUnit,
    MatchLink,
    VersionArticles,
    VersionTransitionSummary,
)
from .utils import article_id_to_sort_key, normalize_for_similarity


def _similarity(a: str, b: str) -> float:
    """
    综合相似度（0~1）：
    - ratio：SequenceMatcher 的整体相似度
    - coverage：匹配块覆盖度（对短文本更友好）
    取二者最大值，兼顾“拆分/合并”情形的覆盖度直觉。
    """
    a_n = normalize_for_similarity(a)
    b_n = normalize_for_similarity(b)
    if not a_n and not b_n:
        return 1.0
    if not a_n or not b_n:
        return 0.0
    sm = SequenceMatcher(None, a_n, b_n)
    ratio = sm.ratio()
    blocks = sm.get_matching_blocks()
    match_len = sum(bl.size for bl in blocks)
    coverage = match_len / max(1, min(len(a_n), len(b_n)))
    return float(max(ratio, coverage))


class _DSU:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            self.p[ra] = rb
        elif self.r[ra] > self.r[rb]:
            self.p[rb] = ra
        else:
            self.p[rb] = ra
            self.r[ra] += 1


@dataclass(frozen=True)
class _Node:
    node_id: int
    version_idx: int
    version: str
    article_id: str
    content: str


@dataclass(frozen=True)
class _Edge:
    u: int
    v: int
    score: float


def _build_nodes(versions: List[VersionArticles]) -> Tuple[List[_Node], List[List[int]]]:
    """构建全体节点列表，以及 version_idx -> [node_id...] 映射。"""
    nodes: List[_Node] = []
    by_version: List[List[int]] = [[] for _ in versions]
    nid = 0
    for vi, v in enumerate(versions):
        for a in v.articles:
            nodes.append(
                _Node(
                    node_id=nid,
                    version_idx=vi,
                    version=v.version,
                    article_id=a.id,
                    content=a.content,
                )
            )
            by_version[vi].append(nid)
            nid += 1
    return nodes, by_version


def _build_edges(
    nodes: List[_Node],
    by_version: List[List[int]],
    sim_threshold: float,
    top_k: int = 6,
) -> List[_Edge]:
    """
    在相邻版本之间构建匹配边：
    - 若 sim >= threshold，则连边
    - 另外限制每个“新版本节点”最多保留 top_k 条高分边，避免噪声合并
    """
    edges: List[_Edge] = []

    for vi in tqdm(range(len(by_version) - 1), desc="构建相邻版本匹配边"):
        prev_ids = by_version[vi]
        next_ids = by_version[vi + 1]
        if not prev_ids or not next_ids:
            continue

        for nid in next_ids:
            cand: List[Tuple[float, int]] = []
            n = nodes[nid]
            for pid in prev_ids:
                p = nodes[pid]
                s = _similarity(p.content, n.content)
                if s >= sim_threshold:
                    cand.append((s, pid))

            if not cand:
                continue

            cand.sort(key=lambda x: x[0], reverse=True)
            for s, pid in cand[:top_k]:
                edges.append(_Edge(u=pid, v=nid, score=float(s)))

    return edges


def build_evolution_units(
    versions: List[VersionArticles], sim_threshold: float = 0.40
) -> List[EvolutionUnit]:
    """生成未排序的演变单元（Output3 的核心）。"""
    nodes, by_version = _build_nodes(versions)
    if not nodes:
        return []

    edges = _build_edges(nodes, by_version, sim_threshold=sim_threshold)

    dsu = _DSU(len(nodes))
    for e in edges:
        dsu.union(e.u, e.v)

    comps: Dict[int, List[int]] = {}
    for n in nodes:
        r = dsu.find(n.node_id)
        comps.setdefault(r, []).append(n.node_id)

    last_idx = len(versions) - 1
    units: List[EvolutionUnit] = []

    for _, node_ids in comps.items():
        node_ids_sorted = sorted(node_ids, key=lambda nid: (nodes[nid].version_idx, article_id_to_sort_key(nodes[nid].article_id)))

        version_indices = sorted({nodes[nid].version_idx for nid in node_ids_sorted})
        born_vi = version_indices[0]
        born_version = versions[born_vi].version

        born_articles = [nodes[nid] for nid in node_ids_sorted if nodes[nid].version_idx == born_vi]
        born_key = min(article_id_to_sort_key(a.article_id) for a in born_articles) if born_articles else (10**9, 0)

        survives_to_last = any(nodes[nid].version_idx == last_idx for nid in node_ids_sorted)
        last_present = max(nodes[nid].version_idx for nid in node_ids_sorted)
        death_version = None
        if (not survives_to_last) and last_present < last_idx:
            death_version = versions[last_present + 1].version

        # timeline: version -> [articles]
        timeline: Dict[str, List[ArticleSnapshot]] = {}
        for vi in version_indices:
            vname = versions[vi].version
            arts = [
                ArticleSnapshot(id=nodes[nid].article_id, content=nodes[nid].content)
                for nid in node_ids_sorted
                if nodes[nid].version_idx == vi
            ]
            arts.sort(key=lambda x: article_id_to_sort_key(x.id))
            timeline[vname] = arts

        # transitions summary: 在相邻版本之间，收集组件内的边
        transitions: List[VersionTransitionSummary] = []
        for vi in range(len(versions) - 1):
            from_v = versions[vi].version
            to_v = versions[vi + 1].version
            from_nodes = [nid for nid in node_ids_sorted if nodes[nid].version_idx == vi]
            to_nodes = [nid for nid in node_ids_sorted if nodes[nid].version_idx == vi + 1]
            if not from_nodes or not to_nodes:
                continue

            links: List[MatchLink] = []
            # 组件内：只要有全局边，即认为是该组件的连边
            for fn in from_nodes:
                for tn in to_nodes:
                    # 查找边：我们在 edges 里只存了阈值边
                    # 为避免 O(E) 搜索，这里直接再算一次得分即可（组件内节点数通常很小）
                    s = _similarity(nodes[fn].content, nodes[tn].content)
                    if s >= sim_threshold:
                        links.append(
                            MatchLink(
                                from_id=nodes[fn].article_id,
                                to_id=nodes[tn].article_id,
                                score=float(s),
                            )
                        )
            if links:
                links.sort(key=lambda x: x.score, reverse=True)
                transitions.append(
                    VersionTransitionSummary(from_version=from_v, to_version=to_v, links=links)
                )

        # unit_id：稳定短hash（基于所有节点 version_idx+article_id）
        sig = "|".join(f"{nodes[nid].version_idx}:{nodes[nid].article_id}" for nid in node_ids_sorted)
        h = hashlib.md5(sig.encode("utf-8")).hexdigest()[:10]
        unit_id = f"{born_version}_U{h}"

        units.append(
            EvolutionUnit(
                unit_id=unit_id,
                born_version=born_version,
                born_order_key=[int(born_key[0]), int(born_key[1])],
                survives_to_last=survives_to_last,
                death_version=death_version,
                timeline=timeline,
                transitions=transitions,
            )
        )

    return units


def sort_evolution_units(
    units: List[EvolutionUnit], versions: List[VersionArticles]
) -> List[EvolutionUnit]:
    """按需求的严格顺序排序 Output3。"""
    v_to_idx = {v.version: i for i, v in enumerate(versions)}
    last_version = versions[-1].version

    def death_idx(u: EvolutionUnit) -> int:
        if u.death_version is None:
            return 10**9
        return v_to_idx.get(u.death_version, 10**9)

    def key(u: EvolutionUnit) -> Tuple[int, int, int, int, int]:
        born_i = v_to_idx.get(u.born_version, 10**9)
        survives = 0 if u.survives_to_last else 1
        # 删除组：按死亡更早的先（更符合“在V2被删除/在V3被删除...”的阅读直觉）
        d_i = death_idx(u) if not u.survives_to_last else 10**9
        k1, k2 = (u.born_order_key + [0, 0])[:2]
        return (born_i, survives, d_i, k1, k2)

    # 注意：对于 born_version 相同的 unit，先保留到最后的，再按 death_version 早晚排序删除项
    return sorted(units, key=key)


