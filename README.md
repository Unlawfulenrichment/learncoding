# 法条历史沿革对比与智能分析（PDF 多版本）

本项目用于：**从多版本 PDF 法律文件中抽取法条与立法说明，跨版本追踪法条演变并计算差异，最后调用 LLM API 分析修改意图**，输出结构化 JSON，支持断点续传。

## 目录结构

- `input/城市副中心条例/`：放置 PDF（文件名以 `1版`、`2版`... 开头）  
- `output/{timestamp}_result/`：每次运行的结果输出目录  
- `temp/intent_checkpoint.json`：AI 分析断点文件（可恢复）  
- `main.py`：入口脚本  
- `src/`：模块化实现

## 安装依赖

在项目根目录执行：

```bash
pip install -r requirements.txt
```

## 运行

### 1) 跑完整流程（含 AI 分析）

```bash
python main.py --input_dir "input/城市副中心条例/"
```

程序会在终端提示你输入 **API Key**（仅通过 `input()` 输入，不会写入文件）。

### 2) 只生成 Output1/2/3（不调用 LLM，便于调试）

```bash
python main.py --input_dir "input/城市副中心条例/" --no_ai
```

### 3) 调整匹配阈值

```bash
python main.py --sim_threshold 0.40
```

## 输出说明

每次运行会在 `output/{timestamp}_result/` 生成：

- `output1_articles.json`：逐版本法条集合  
- `output2_explanations.json`：逐版本立法说明集合  
- `output3_evolution.json`：跨版本演变单元（已按规则排序）  
- `output4_evolution_with_ai.json`：在 Output3 基础上注入 AI 意图分析  
- `run_meta.json`：本次运行的元信息与统计

## 断点续传

AI 分析会将每个演变单元的“相邻版本对比任务”保存到 `temp/intent_checkpoint.json`。  
下次启动若检测到该文件，会询问是否恢复（也可用 `--resume` 自动恢复）。

## 常见问题（FAQ）

### Q1：某些 PDF 抽不出文字/抽不出法条？

可能是扫描版 PDF（无可复制文本）。本项目基于 `pdfplumber` 提取文本，**不包含 OCR**。  
建议你先对 PDF 做 OCR（例如用 Acrobat/Office/在线工具），再放入 `input/`。

### Q2：2版“正文+起草说明”混排如何处理？

程序会尝试以“起草说明/立法说明/关于...的说明/说明”等标题行作为锚点切分。  
若识别失败，会保守地把整份当正文（说明为空），保证主流程不断。


