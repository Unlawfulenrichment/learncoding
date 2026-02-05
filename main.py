# Cursor/AI Prompt: 读取 input/城市副中心条例/ 多版本PDF，抽取“第X条”法条与立法说明；用 difflib 相似度跨版本匹配并支持 1:N/N:1 拆分合并链；按出生版本+是否保留到最终版+删除时点进行严格排序生成 Output3；调用 https://yunwu.ai/v1/chat/completions (model=gemini-3-pro-preview) 对每个演变单元逐相邻版本对比进行修改意图分析（只输出JSON），API Key 仅通过 input() 输入；tqdm 进度条+清晰日志；AI阶段每 N(默认5)条保存 temp/ checkpoint，启动询问是否恢复；所有结果输出到 output/{timestamp}_result/。注释与分析均中文；结构：src/models.py,pdf_etl.py,evolution.py,llm_intent.py,checkpoint.py,utils.py。

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from src.checkpoint import IntentCheckpoint
from src.evolution import build_evolution_units, sort_evolution_units
from src.llm_intent import IntentAnalyzer, build_transitions_for_unit
from src.models import EvolutionOutput, ETLOutput, IntentedEvolutionOutput
from src.pdf_etl import parse_versions_from_pdf_dir
from src.utils import ensure_dir, now_timestamp, write_json_atomic, log


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="法条历史沿革对比与智能分析（PDF -> 法条/说明 -> 演变链 -> LLM意图分析）"
    )
    p.add_argument("--input_dir", default="input/城市副中心条例/", help="输入PDF目录")
    p.add_argument("--sim_threshold", type=float, default=0.40, help="匹配阈值（0~1）")
    p.add_argument(
        "--checkpoint_every",
        type=int,
        default=5,
        help="AI分析阶段每处理N个任务保存一次checkpoint",
    )
    p.add_argument(
        "--base_url",
        default="https://yunwu.ai/v1",
        help="LLM API Base URL（OpenAI兼容）",
    )
    p.add_argument("--model", default="gemini-3-pro-preview", help="LLM模型名")
    p.add_argument(
        "--resume",
        action="store_true",
        help="自动尝试恢复（若存在checkpoint则不再询问）",
    )
    p.add_argument(
        "--no_ai",
        action="store_true",
        help="只生成 Output1/2/3，不进行AI意图分析（调试用）",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise SystemExit(f"输入目录不存在: {input_dir}")

    ts = now_timestamp()
    out_dir = Path("output") / f"{ts}_result"
    temp_dir = Path("temp")
    ensure_dir(out_dir)
    ensure_dir(temp_dir)

    log(f"输入目录: {input_dir}")
    log(f"输出目录: {out_dir}")
    log(f"临时目录: {temp_dir}")

    # ===== 模块一：PDF ETL =====
    etl = parse_versions_from_pdf_dir(input_dir)
    etl_out = ETLOutput.model_validate(etl)

    write_json_atomic(out_dir / "output1_articles.json", etl_out.output1.model_dump())
    write_json_atomic(out_dir / "output2_explanations.json", etl_out.output2.model_dump())
    log("已输出 Output1/2（法条与立法说明）")

    # ===== 模块二：演变匹配与排序 =====
    units = build_evolution_units(
        etl_out.output1.versions, sim_threshold=args.sim_threshold
    )
    units_sorted = sort_evolution_units(units, etl_out.output1.versions)
    evo_out = EvolutionOutput(
        versions=[v.version for v in etl_out.output1.versions], units=units_sorted
    )

    write_json_atomic(out_dir / "output3_evolution.json", evo_out.model_dump())
    log(f"已输出 Output3（演变单元）: 共 {len(evo_out.units)} 个单元")

    if args.no_ai:
        log("--no_ai 已启用：跳过AI意图分析。")
        return

    # ===== 模块三：AI 意图分析（断点续传） =====
    ckpt_path = temp_dir / "intent_checkpoint.json"
    ckpt = IntentCheckpoint(ckpt_path)
    ckpt.load()

    if ckpt.has_any():
        if args.resume:
            do_resume = True
        else:
            ans = input(f"检测到断点文件 {ckpt_path}，是否恢复？(Y/N): ").strip().lower()
            do_resume = ans in {"y", "yes", "是", "1"}
        if not do_resume:
            log("用户选择不恢复：将清空断点文件并重新分析。")
            ckpt.clear()
            ckpt.save()

    api_key = input("请输入 API Key（不会写入文件）：").strip()
    if not api_key:
        raise SystemExit("API Key 不能为空。")

    analyzer = IntentAnalyzer(api_key=api_key, base_url=args.base_url, model=args.model)

    # 将“unit 的相邻版本对比”摊平成任务列表，便于 checkpoint（task_key -> result）
    tasks = []
    for unit in evo_out.units:
        tasks.extend(build_transitions_for_unit(unit, evo_out.versions, etl_out.output2))

    log(f"AI分析任务数（相邻版本对比）：{len(tasks)}")

    processed = 0
    for t in tqdm(tasks, desc="AI意图分析"):
        if ckpt.has(t.task_key):
            continue
        result = analyzer.analyze_transition(t)
        ckpt.set(t.task_key, result.model_dump())
        processed += 1
        if processed % int(args.checkpoint_every) == 0:
            ckpt.save()

    ckpt.save()
    log("AI意图分析完成（含断点保存）。")

    # 将 checkpoint 结果注入到 Output3，形成 Output4
    injected_units = []
    for unit in evo_out.units:
        injected_units.append(
            analyzer.inject_unit_results(unit, evo_out.versions, etl_out.output2, ckpt)
        )

    out4 = IntentedEvolutionOutput(
        versions=evo_out.versions,
        units=injected_units,
        meta={
            "base_url": args.base_url,
            "model": args.model,
            "sim_threshold": args.sim_threshold,
        },
    )
    write_json_atomic(out_dir / "output4_evolution_with_ai.json", out4.model_dump())
    log("已输出 Output4（注入AI分析结果）")

    # 同时输出一个简短的 run_meta，方便溯源
    meta = {
        "input_dir": str(input_dir),
        "output_dir": str(out_dir),
        "temp_checkpoint": str(ckpt_path),
        "versions": evo_out.versions,
        "counts": {
            "versions": len(evo_out.versions),
            "units": len(evo_out.units),
            "ai_tasks": len(tasks),
            "ai_completed": len(ckpt.data),
        },
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log("运行元信息已输出：run_meta.json")


if __name__ == "__main__":
    main()


