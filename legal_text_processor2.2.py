#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律文本清洗和预处理系统

功能描述：
    本模块用于对法律文本进行清洗和预处理，主要包括：
    1. 将法律全文按"第*条"拆分为独立法条
    2. 将中文数字（日期、金额等）转换为阿拉伯数字
    3. 对法条进行中文分词
    4. 清洗停用词、标点符号和特殊字符
    5. 生成净词库并去重
    6. 输出为CSV格式文件

输入：
    - input/行政处罚法全文.txt: 法律全文文本文件（UTF-8编码）

输出：
    - output/articles.csv: 法条列表（序号、法条内容）
    - output/cleaned_words.csv: 净词库（序号、词汇）

    注意：本版本成功生成cleaned_words.csv文件，属于ltp任务最终稿。

作者：Lucien
日期：2026.01.08
"""

import os
import re
import csv
import jieba
import torch
from pathlib import Path
from tqdm import tqdm
from typing import List, Set, Tuple, Dict, Any
from ltp import LTP


def setup_folders(input_dir: str = "input", output_dir: str = "output") -> Tuple[Path, Path]:
    """
    检查并创建输入和输出文件夹
    
    参数：
        input_dir: 输入文件夹路径，默认为"input"
        output_dir: 输出文件夹路径，默认为"output"
    
    返回：
        Tuple[Path, Path]: (输入文件夹路径对象, 输出文件夹路径对象)
    """
    # 获取当前脚本所在目录
    base_dir = Path(__file__).parent.absolute()
    
    # 构建输入和输出文件夹路径
    input_path = base_dir / input_dir
    output_path = base_dir / output_dir
    
    # 如果文件夹不存在，则创建
    input_path.mkdir(exist_ok=True)
    output_path.mkdir(exist_ok=True)
    
    print(f"✓ 输入文件夹: {input_path}")
    print(f"✓ 输出文件夹: {output_path}")
    
    return input_path, output_path


def split_articles(text: str) -> List[str]:
    """
    将法律全文按"第*条"拆分为独立的法条
    
    参数：
        text: 法律全文文本
    
    返回：
        List[str]: 法条列表，每个元素为一个独立的法条文本
    """
    # 匹配"第*条　"的正则表达式模式
    # 匹配中文数字：一、二、三...十、百、千、万等
    pattern = r'第[一二三四五六七八九十百千万]+条　'
    
    # 找到所有法条的开始位置
    matches = list(re.finditer(pattern, text))
    
    if not matches:
        return []
    
    articles = []
    
    # 提取每个法条的内容
    for i, match in enumerate(matches):
        start_pos = match.start()
        
        # 确定法条的结束位置（下一个法条的开始位置，或文本末尾）
        if i + 1 < len(matches):
            end_pos = matches[i + 1].start()
        else:
            end_pos = len(text)
        
        # 提取法条文本
        article_text = text[start_pos:end_pos].strip()
        if article_text:
            articles.append(article_text)
    
    return articles


def convert_chinese_number_to_arabic(chinese_num: str) -> int:
    """
    将中文数字转换为阿拉伯数字
    
    参数：
        chinese_num: 中文数字字符串，如"五千"、"两万"等
    
    返回：
        int: 对应的阿拉伯数字
    """
    # 中文数字到阿拉伯数字的映射字典
    chinese_digit_map = {
        '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
        '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
        '十': 10, '百': 100, '千': 1000, '万': 10000,
        '两': 2, '俩': 2
    }
    
    # 处理特殊情况：单独的数字
    if chinese_num in chinese_digit_map:
        return chinese_digit_map[chinese_num]
    
    # 处理空字符串
    if not chinese_num:
        return 0
    
    result = 0
    temp = 0
    
    # 遍历中文数字字符串
    for char in chinese_num:
        if char in ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九', '两', '俩']:
            temp = chinese_digit_map[char]
        elif char == '十':
            if temp == 0:
                temp = 10
            else:
                temp *= 10
        elif char == '百':
            if temp == 0:
                temp = 100
            else:
                temp *= 100
        elif char == '千':
            if temp == 0:
                temp = 1000
            else:
                temp *= 1000
        elif char == '万':
            result += temp
            result *= 10000
            temp = 0
    
    result += temp
    return result


def convert_chinese_year_to_arabic(chinese_year: str) -> str:
    """
    将中文年份转换为阿拉伯数字年份
    
    参数：
        chinese_year: 中文年份字符串，如"一九九六"
    
    返回：
        str: 阿拉伯数字年份字符串，如"1996"
    """
    # 中文数字到阿拉伯数字的映射
    digit_map = {
        '零': '0', '一': '1', '二': '2', '三': '3', '四': '4',
        '五': '5', '六': '6', '七': '7', '八': '8', '九': '9'
    }
    
    # 将每个中文字符转换为对应的数字
    result = ''.join([digit_map.get(char, char) for char in chinese_year])
    return result


def convert_amounts_and_dates(text: str) -> str:
    """
    将文本中的中文金额和日期转换为阿拉伯数字
    
    参数：
        text: 原始文本
    
    返回：
        str: 转换后的文本
    """
    # 金额转换：匹配"数字+元"或"数字+万元"等模式
    # 例如："五千元" -> "5000元", "两万元" -> "20000元"
    amount_patterns = [
        (r'([一二三四五六七八九十百千万两]+)元', lambda m: f'{convert_chinese_number_to_arabic(m.group(1))}元'),
        (r'([一二三四五六七八九十百千万两]+)万元', lambda m: f'{convert_chinese_number_to_arabic(m.group(1)) * 10000}元'),
    ]
    
    # 日期转换：匹配年份、月份、日期
    # 例如："一九九六年" -> "1996年", "三月" -> "3月"
    date_patterns = [
        (r'([一二三四五六七八九零]+)年', lambda m: convert_chinese_year_to_arabic(m.group(1)) + '年'),
        (r'([一二三四五六七八九十]+)月', lambda m: f'{convert_chinese_number_to_arabic(m.group(1))}月'),
        (r'([一二三四五六七八九十]+)日', lambda m: f'{convert_chinese_number_to_arabic(m.group(1))}日'),
    ]
    
    # 应用所有转换规则
    converted_text = text
    for pattern, replacement in amount_patterns + date_patterns:
        converted_text = re.sub(pattern, replacement, converted_text)
    
    return converted_text


def get_stopwords() -> Set[str]:
    """
    构建停用词库
    
    返回：
        Set[str]: 停用词集合
    """
    # 常见中文停用词
    common_stopwords = {
        '的', '了', '和', '是', '在', '等', '与', '或', '及', '为',
        '有', '就', '都', '也', '还', '但', '而', '以', '对', '从',
        '由', '向', '到', '被', '让', '使', '将', '把', '给', '用',
        '可', '能', '要', '会', '应', '该', '当', '如', '若', '则',
        '此', '其', '这', '那', '各', '每', '各', '个', '些', '种',
        '项', '条', '款', '目', '章', '节', '篇', '部', '分'
    }
    
    # 标点符号
    punctuation = {
        '，', '。', '；', '：', '！', '？', '、', '"', '"', "'", "'",
        '（', '）', '【', '】', '《', '》', '〈', '〉', '「', '」',
        '『', '』', '〔', '〕', '…', '—', '–', '·', '　', ' ', '\t', '\n', '\r'
    }
    
    # 法律文本常见停用词
    legal_stopwords = {
        '本法', '规定', '应当', '可以', '必须', '不得', '应当', '需要',
        '根据', '依照', '按照', '依据', '适用', '适用', '适用', '适用',
        '有关', '相关', '相应', '其他', '其他', '其他', '其他', '其他',
        '以下', '以上', '以内', '以外', '之前', '之后', '期间', '期限',
        '进行', '实施', '作出', '给予', '采取', '执行', '履行', '完成'
    }
    
    # 合并所有停用词
    all_stopwords = common_stopwords | punctuation | legal_stopwords
    
    return all_stopwords


def load_hit_stopwords(stopwords_file: str = "分词停词表/hit_stopwords.txt") -> Set[str]:
    """
    加载哈工大停词表
    
    参数：
        stopwords_file: 停词表文件路径
    
    返回：
        Set[str]: 停词集合
    """
    base_dir = Path(__file__).parent.absolute()
    stopwords_path = base_dir / stopwords_file
    
    stopwords = set()
    
    if stopwords_path.exists():
        with open(stopwords_path, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    stopwords.add(word)
        print(f"✓ 加载哈工大停词表: {len(stopwords)} 个词")
    else:
        print(f"警告：停词表文件不存在: {stopwords_path}")
    
    return stopwords


def segment_text(text: str) -> List[str]:
    """
    对文本进行中文分词
    
    参数：
        text: 待分词的文本
    
    返回：
        List[str]: 分词结果列表
    """
    # 使用jieba进行分词
    words = jieba.cut(text, cut_all=False)
    return list(words)


def clean_words(words: List[str], stopwords: Set[str]) -> List[str]:
    """
    清洗词汇，去除停用词、标点符号和特殊字符
    
    参数：
        words: 分词后的词汇列表
        stopwords: 停用词集合
    
    返回：
        List[str]: 清洗后的词汇列表
    """
    cleaned = []
    
    for word in words:
        # 去除空白字符
        word = word.strip()
        
        # 跳过空字符串
        if not word:
            continue
        
        # 跳过停用词
        if word in stopwords:
            continue
        
        # 跳过纯标点符号
        if re.match(r'^[^\w\u4e00-\u9fa5]+$', word):
            continue
        
        # 保留词汇（中文、英文、数字）
        if re.search(r'[\u4e00-\u9fa5a-zA-Z0-9]', word):
            cleaned.append(word)
    
    return cleaned


def split_sentences(text: str) -> List[str]:
    """
    将法条文本分割成句子
    
    参数：
        text: 法条文本
    
    返回：
        List[str]: 句子列表
    """
    # 按句号、分号、问号、感叹号、换行符分割
    # 使用正则表达式分割
    sentences = re.split(r'[。；！？\n]', text)
    
    # 过滤空句子
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return sentences


def extract_article_number(article_text: str) -> str:
    """
    从法条文本中提取条款编号（阿拉伯数字）
    
    参数：
        article_text: 法条文本，如"第一条　为了规范..."
    
    返回：
        str: 条款编号，如"1"
    """
    # 匹配"第*条"模式
    pattern = r'第([一二三四五六七八九十百千万]+)条'
    match = re.search(pattern, article_text)
    
    if match:
        chinese_num = match.group(1)
        arabic_num = convert_chinese_number_to_arabic(chinese_num)
        return str(arabic_num)
    
    return ""


def extract_numbers(text: str) -> List[str]:
    """
    从文本中提取数字（阿拉伯数字）
    
    参数：
        text: 文本内容
    
    返回：
        List[str]: 提取的数字列表（字符串格式）
    """
    # 匹配数字（包括整数和小数）
    numbers = re.findall(r'\d+\.?\d*', text)
    return numbers


def format_srl_to_string(srl_result: List, word_count: int) -> str:
    """
    将 SRL（语义角色标注）结果转换为字符串格式
    
    参数：
        srl_result: SRL 结果，通常是包含多个谓词的列表
        word_count: 句子中的词数
    
    返回：
        str: 格式化的字符串，如"谓词0-A0:1,A1:3;谓词1-A0:5"
    """
    if not srl_result:
        return ""
    
    srl_parts = []
    
    # SRL 结果通常是列表，每个元素代表一个谓词的论元
    # 格式可能是: [{predicate_index: {role: [arg_indices]}}] 或类似结构
    try:
        if isinstance(srl_result, list):
            for pred_idx, pred_result in enumerate(srl_result):
                if isinstance(pred_result, dict):
                    role_parts = []
                    for role, args in pred_result.items():
                        if isinstance(args, (list, tuple)):
                            arg_str = ",".join([str(arg) for arg in args])
                        else:
                            arg_str = str(args)
                        role_parts.append(f"{role}:{arg_str}")
                    if role_parts:
                        srl_parts.append(f"谓词{pred_idx}-{';'.join(role_parts)}")
        elif isinstance(srl_result, dict):
            # 如果是字典格式
            for pred_idx, (pred_key, pred_data) in enumerate(srl_result.items()):
                role_parts = []
                if isinstance(pred_data, dict):
                    for role, args in pred_data.items():
                        if isinstance(args, (list, tuple)):
                            arg_str = ",".join([str(arg) for arg in args])
                        else:
                            arg_str = str(args)
                        role_parts.append(f"{role}:{arg_str}")
                if role_parts:
                    srl_parts.append(f"谓词{pred_idx}-{';'.join(role_parts)}")
    except Exception:
        # 如果格式不匹配，返回字符串表示
        return str(srl_result)
    
    return ";".join(srl_parts) if srl_parts else ""


def format_sdp_to_string(sdp_result: List, word_idx: int, word_count: int) -> str:
    """
    将 SDP（语义依存分析）结果转换为字符串格式（针对特定词）
    
    参数：
        sdp_result: SDP 结果，通常是 (head, label) 元组列表
        word_idx: 当前词的索引（0-based）
        word_count: 句子中的词数
    
    返回：
        str: 格式化的字符串，如"2-AGT"（父节点是第2个词，关系是AGT）
    """
    if not sdp_result or word_idx >= len(sdp_result):
        return ""
    
    try:
        sdp_item = sdp_result[word_idx]
        if isinstance(sdp_item, (list, tuple)) and len(sdp_item) >= 2:
            head_idx, label = sdp_item[0], sdp_item[1]
            return f"{head_idx}-{label}"
        elif isinstance(sdp_item, dict):
            # 如果是字典格式
            head_idx = sdp_item.get('head', sdp_item.get('head_idx', ''))
            label = sdp_item.get('label', sdp_item.get('rel', ''))
            return f"{head_idx}-{label}"
    except Exception:
        pass
    
    return ""

'''
根据Gemini的解答，问题出在这里：根据你提供的代码和报错日志，问题出在 LTP 4.x 版本的 API 返回结构 与你的代码逻辑（特别是 process_ltp_output 函数）不匹配。

报错 0 和 'str' object cannot be interpreted as an integer 是因为代码试图用处理列表的方式去处理 LTP 4.x 返回的字典/对象。

def process_ltp_output(output: Any, sentence_id: int, article_no: str) -> List[Dict[str, Any]]:
    """
    处理 LTP pipeline 的输出结果，转换为字典列表
    
    参数：
        output: LTP pipeline 的输出对象
        sentence_id: 句子编号（在同一条法条内）
        article_no: 条款编号（字符串）
    
    返回：
        List[Dict[str, Any]]: 每个词的详细信息字典列表
    """
    results = []
    
    try:
        # 获取各项结果（LTP 输出通常是每个句子一个列表）
        # 由于我们每次处理一个句子，所以取第一个元素
        cws_list = output.cws[0] if output.cws and len(output.cws) > 0 else []
        pos_list = output.pos[0] if output.pos and len(output.pos) > 0 else []
        ner_list = output.ner[0] if output.ner and len(output.ner) > 0 else []
        dep_list = output.dep[0] if output.dep and len(output.dep) > 0 else []
        srl_list = output.srl[0] if output.srl and len(output.srl) > 0 else []
        sdp_list = output.sdp[0] if output.sdp and len(output.sdp) > 0 else []
        
        word_count = len(cws_list)
        
        # 处理 NER：找到每个词对应的命名实体
        ner_dict = {}
        for ner_item in ner_list:
            if isinstance(ner_item, (list, tuple)) and len(ner_item) >= 3:
                start_idx, end_idx, entity_type = ner_item[0], ner_item[1], ner_item[2]
                for idx in range(start_idx, end_idx):
                    ner_dict[idx] = entity_type
            elif isinstance(ner_item, dict):
                start_idx = ner_item.get('start', ner_item.get('begin', -1))
                end_idx = ner_item.get('end', -1)
                entity_type = ner_item.get('type', ner_item.get('label', ''))
                if start_idx >= 0 and end_idx > start_idx:
                    for idx in range(start_idx, end_idx):
                        ner_dict[idx] = entity_type
        
        # 为每个词创建记录
        for word_idx, word in enumerate(cws_list):
            # 获取词性
            pos_tag = pos_list[word_idx] if word_idx < len(pos_list) else ""
            
            # 获取命名实体
            ner_tag = ner_dict.get(word_idx, "")
            
            # 获取依存关系
            dep_head = ""
            dep_label = ""
            if word_idx < len(dep_list):
                dep_item = dep_list[word_idx]
                if isinstance(dep_item, (list, tuple)) and len(dep_item) >= 2:
                    dep_head = str(dep_item[0])
                    dep_label = str(dep_item[1])
                elif isinstance(dep_item, dict):
                    dep_head = str(dep_item.get('head', dep_item.get('head_idx', '')))
                    dep_label = str(dep_item.get('label', dep_item.get('rel', '')))
            
            # 获取 SRL 结果（转换为字符串）
            srl_tags = format_srl_to_string(srl_list, word_count)
            
            # 获取 SDP 结果（转换为字符串）
            sdp_label = format_sdp_to_string(sdp_list, word_idx, word_count)
            
            # 创建记录字典
            record = {
                'Article_No': article_no,
                'Sentence_ID': sentence_id,
                'Word_Idx': word_idx + 1,  # 从1开始计数
                'Word': word,
                'POS': pos_tag,
                'NER': ner_tag,
                'Dep_Head': dep_head,
                'Dep_Label': dep_label,
                'SRL_Tags': srl_tags,
                'SDP_Label': sdp_label
            }
            
            results.append(record)
    
    except Exception as e:
        print(f"处理 LTP 输出时出错: {e}")
        # 即使出错也返回部分结果
    
    return results
'''
'''
# Gemini提供的第二次修改版本
def process_ltp_output(output: Any, sentence_id: int, article_no: str) -> List[Dict[str, Any]]:
    results = []
    try:
        # 1. 提取各个任务的结果 (适配 LTP 4.x 结构)
        # 假设 output 是 ltp.pipeline 的返回值
        cws = output.cws[0] if hasattr(output, 'cws') else []
        pos = output.pos[0] if hasattr(output, 'pos') else []
        ner = output.ner[0] if hasattr(output, 'ner') else []
        dep = output.dep[0] if hasattr(output, 'dep') else []
        sdp = output.sdp[0] if hasattr(output, 'sdp') else []
        srl = output.srl[0] if hasattr(output, 'srl') else []

        if not cws:
            return []

        # 2. 预处理 NER (命名实体识别)
        ner_dict = {}
        for ner_item in ner:
            # 兼容处理：可能是字典 {'label':...} 也可能是元组 ('ORG', 0, 2)
            if isinstance(ner_item, dict):
                label, start, end = ner_item.get('label'), ner_item.get('start'), ner_item.get('end')
            else:
                label, start, end = ner_item[0], ner_item[1], ner_item[2]
            
            for i in range(start, end):
                ner_dict[i] = label

        # 3. 循环处理每一个词
        for word_idx, word in enumerate(cws):
            # 获取词性
            pos_tag = pos[word_idx] if word_idx < len(pos) else ""
            
            # 获取依存句法 (DEP)
            dep_head, dep_label = "", ""
            if word_idx < len(dep):
                d_item = dep[word_idx]
                # 兼容处理：可能是字典 {'head': 1, 'label': 'SBV'} 也可能是元组 (1, 'SBV')
                if isinstance(d_item, dict):
                    dep_head = str(d_item.get('head', ''))
                    dep_label = d_item.get('label', '')
                elif isinstance(d_item, tuple):
                    dep_head = str(d_item[0])
                    dep_label = d_item[1]

            # 获取语义依存 (SDP)
            sdp_info = ""
            if word_idx < len(sdp):
                s_item = sdp[word_idx]
                # SDP 结构通常是列表嵌套
                if isinstance(s_item, list) and len(s_item) > 0:
                    first = s_item[0]
                    if isinstance(first, dict):
                        sdp_info = f"{first.get('head')}-{first.get('label')}"
                    else:
                        sdp_info = f"{first[0]}-{first[1]}"

            # 封装记录
            record = {
                'Article_No': article_no,
                'Sentence_ID': sentence_id,
                'Word_Idx': word_idx + 1,
                'Word': word,
                'POS': pos_tag,
                'NER': ner_dict.get(word_idx, ""),
                'Dep_Head': dep_head,
                'Dep_Label': dep_label,
                'SRL_Tags': str(srl[word_idx]) if word_idx < len(srl) else "",
                'SDP_Label': sdp_info
            }
            results.append(record)

    except Exception as e:
        # 如果还是报错，打印出到底哪一环节出了问题，以及当时的数据类型
        print(f"\n[!] 处理第 {article_no} 条时崩溃: {e}")
        # 这里可以临时加一行 print(f"DEBUG: dep type is {type(dep)}") 来观察
    
    return results
'''
'''
#cursort提供的第三次修改版本
def process_ltp_output(output: Any, sentence_id: int, article_no: str) -> List[Dict[str, Any]]:
    """
    处理 LTP pipeline 的输出结果，转换为字典列表
    
    参数：
        output: LTP pipeline 的输出对象
        sentence_id: 句子编号（在同一条法条内）
        article_no: 条款编号（字符串）
    
    返回：
        List[Dict[str, Any]]: 每个词的详细信息字典列表
    """
    results = []
    
    try:
        # LTP 4.x 返回的是对象，使用属性访问
        cws = output.cws[0] if hasattr(output, 'cws') and output.cws and len(output.cws) > 0 else []
        pos = output.pos[0] if hasattr(output, 'pos') and output.pos and len(output.pos) > 0 else []
        ner = output.ner[0] if hasattr(output, 'ner') and output.ner and len(output.ner) > 0 else []
        dep = output.dep[0] if hasattr(output, 'dep') and output.dep and len(output.dep) > 0 else []
        sdp = output.sdp[0] if hasattr(output, 'sdp') and output.sdp and len(output.sdp) > 0 else []
        srl = output.srl[0] if hasattr(output, 'srl') and output.srl and len(output.srl) > 0 else []

        if not cws or len(cws) == 0:
            return []

        # 处理 NER（命名实体识别）
        ner_dict = {}
        if ner:  # 确保 ner 不为空
            for ner_item in ner:
                try:
                    # 兼容处理：可能是字典 {'label':..., 'start':..., 'end':...} 也可能是元组
                    if isinstance(ner_item, dict):
                        label = ner_item.get('label', '')
                        start = ner_item.get('start', 0)
                        end = ner_item.get('end', 0)
                    elif isinstance(ner_item, (list, tuple)) and len(ner_item) >= 3:
                        label = ner_item[0]
                        start = ner_item[1]
                        end = ner_item[2]
                    else:
                        continue
                    
                    # 确保 start 和 end 是整数
                    if start is not None and end is not None:
                        try:
                            start = int(start)
                            end = int(end)
                            for i in range(start, end):
                                ner_dict[i] = label
                        except (ValueError, TypeError):
                            pass
                except Exception:
                    continue

        # 为每个词创建记录
        for word_idx, word in enumerate(cws):
            # 获取词性
            pos_tag = pos[word_idx] if word_idx < len(pos) else ""
            
            # 获取命名实体
            ner_tag = ner_dict.get(word_idx, "")
            
            # 处理 DEP (依存句法)
            dep_head = ""
            dep_label = ""
            if word_idx < len(dep) and dep[word_idx] is not None:
                d_item = dep[word_idx]
                try:
                    if isinstance(d_item, dict):
                        dep_head = str(d_item.get('head', ''))
                        dep_label = str(d_item.get('label', ''))
                    elif isinstance(d_item, (list, tuple)) and len(d_item) >= 2:
                        dep_head = str(d_item[0])
                        dep_label = str(d_item[1])
                except Exception:
                    pass

            # 处理 SDP (语义依存)
            sdp_info = ""
            if word_idx < len(sdp) and sdp[word_idx] is not None:
                s_item = sdp[word_idx]
                try:
                    if isinstance(s_item, list) and len(s_item) > 0:
                        first = s_item[0]
                        if isinstance(first, dict):
                            head = first.get('head', '')
                            label = first.get('label', '')
                            if head is not None and label:
                                sdp_info = f"{head}-{label}"
                        elif isinstance(first, (list, tuple)) and len(first) >= 2:
                            sdp_info = f"{first[0]}-{first[1]}"
                    elif isinstance(s_item, dict):
                        head = s_item.get('head', '')
                        label = s_item.get('label', '')
                        if head is not None and label:
                            sdp_info = f"{head}-{label}"
                except Exception:
                    pass

            # 处理 SRL (语义角色标注) - 简化处理
            srl_tags = ""
            if word_idx < len(srl) and srl[word_idx] is not None:
                try:
                    srl_tags = str(srl[word_idx])
                except Exception:
                    pass

            # 创建记录字典
            record = {
                'Article_No': article_no,
                'Sentence_ID': sentence_id,
                'Word_Idx': word_idx + 1,
                'Word': str(word) if word else "",
                'POS': str(pos_tag) if pos_tag else "",
                'NER': str(ner_tag) if ner_tag else "",
                'Dep_Head': dep_head,
                'Dep_Label': dep_label,
                'SRL_Tags': srl_tags,
                'SDP_Label': sdp_info
            }
            results.append(record)

    except Exception as e:
        # 打印详细的错误信息以便调试
        import traceback
        print(f"\n[错误] 处理条款 {article_no} 句子 {sentence_id} 时出错: {e}")
        print(f"错误类型: {type(e).__name__}")
        traceback.print_exc()
        # 尝试打印 output 的类型和结构
        try:
            print(f"Output 类型: {type(output)}")
            if hasattr(output, '__dict__'):
                print(f"Output 属性: {list(output.__dict__.keys())}")
        except:
            pass
    
    return results
'''
#geminie 3.0 pro提供的第四次修改版本
def process_ltp_output(output: Any, sentence_id: int, article_no: str) -> List[Dict[str, Any]]:
    results = []
    try:
        # 1. 提取基础数据
        cws = output.cws[0] if hasattr(output, 'cws') and output.cws else []
        pos = output.pos[0] if hasattr(output, 'pos') and output.pos else []
        ner = output.ner[0] if hasattr(output, 'ner') and output.ner else []
        dep = output.dep[0] if hasattr(output, 'dep') and output.dep else None
        sdp = output.sdp[0] if hasattr(output, 'sdp') and output.sdp else None
        srl = output.srl[0] if hasattr(output, 'srl') and output.srl else None
        # ========================================================
        # 【在此处添加调试代码】
        # 此时 dep 变量已经被赋值，我们可以观察它的真实面目
        print(f"\n[DEBUG] 条款:{article_no} 句子:{sentence_id}")
        print(f"[DEBUG] Type of dep: {type(dep)}")
        print(f"[DEBUG] Value of dep: {dep}")
        if not cws: return []

        # 2. 预处理 NER
        ner_dict = {}
        for ner_item in ner:
            if isinstance(ner_item, dict):
                label, start, end = ner_item.get('label'), ner_item.get('start'), ner_item.get('end')
            else:
                label, start, end = ner_item[0], ner_item[1], ner_item[2]
            for i in range(start, end): ner_dict[i] = label

        # 3. 逐词处理
        for word_idx, word in enumerate(cws):
            # --- 处理 DEP (兼容两种格式) ---
            dep_head, dep_label = "", ""
            if dep is not None:
                # 格式 A: {'head': [...], 'label': [...]}
                if isinstance(dep, dict) and 'head' in dep:
                    if word_idx < len(dep['head']):
                        dep_head = str(dep['head'][word_idx])
                        dep_label = str(dep['label'][word_idx])
                # 格式 B: [(1, 'SBV'), (0, 'HED')] 或 [{'head': 1, ...}]
                elif isinstance(dep, list) and word_idx < len(dep):
                    item = dep[word_idx]
                    if isinstance(item, dict):
                        dep_head, dep_label = str(item.get('head', '')), str(item.get('label', ''))
                    elif isinstance(item, (tuple, list)):
                        dep_head, dep_label = str(item[0]), str(item[1])

            # --- 处理 SDP (兼容两种格式) ---
            sdp_info = ""
            if sdp is not None:
                if isinstance(sdp, dict) and 'head' in sdp:
                    # 某些版本 SDP 也是字典格式
                    if word_idx < len(sdp['head']):
                        sdp_info = f"{sdp['head'][word_idx]}-{sdp['label'][word_idx]}"
                elif isinstance(sdp, list) and word_idx < len(sdp):
                    item = sdp[word_idx]
                    if item: # item 可能是列表 [{head, label}, ...]
                        if isinstance(item, list) and len(item) > 0:
                            target = item[0]
                            if isinstance(target, dict):
                                sdp_info = f"{target.get('head')}-{target.get('label')}"
                            else:
                                sdp_info = f"{target[0]}-{target[1]}"

            # --- 处理 SRL ---
            srl_tag = ""
            if srl is not None:
                if isinstance(srl, list) and word_idx < len(srl):
                    srl_tag = str(srl[word_idx])
                elif isinstance(srl, dict) and word_idx in srl:
                    srl_tag = str(srl[word_idx])

            record = {
                'Article_No': article_no,
                'Sentence_ID': sentence_id,
                'Word_Idx': word_idx + 1,
                'Word': word,
                'POS': pos[word_idx] if word_idx < len(pos) else "",
                'NER': ner_dict.get(word_idx, ""),
                'Dep_Head': dep_head,
                'Dep_Label': dep_label,
                'SRL_Tags': srl_tag,
                'SDP_Label': sdp_info
            }
            results.append(record)
    except Exception as e:
        print(f"解析出错: {e}")
    return results




def process_articles(articles: List[str]) -> Tuple[List[str], Set[str]]:
    """
    处理所有法条，生成净词库
    
    参数：
        articles: 法条列表
    
    返回：
        Tuple[List[str], Set[str]]: (所有法条文本列表, 净词库集合)
    """
    # 获取停用词库
    stopwords = get_stopwords()
    
    # 存储所有净词
    all_words = set()
    
    # 存储处理后的法条文本（用于后续提取数字）
    processed_articles = []
    
    # 遍历所有法条进行处理
    for article in tqdm(articles, desc="处理法条", unit="条"):
        # 步骤1：转换中文数字（金额、日期）
        converted_text = convert_amounts_and_dates(article)
        processed_articles.append(converted_text)
        
        # 步骤2：提取数字
        numbers = extract_numbers(converted_text)
        for num in numbers:
            all_words.add(num)
        
        # 步骤3：分词
        words = segment_text(converted_text)
        
        # 步骤4：清洗停用词
        cleaned_words = clean_words(words, stopwords)
        
        # 步骤5：添加到总词库
        for word in cleaned_words:
            # 跳过纯数字（已在步骤2中提取）
            if not re.match(r'^\d+\.?\d*$', word):
                all_words.add(word)
    
    return processed_articles, all_words


def process_articles_with_ltp(articles: List[str], ltp_model: Any, hit_stopwords: Set[str]) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    使用 LTP 处理所有法条，生成分析结果和净词库
    
    参数：
        articles: 法条列表
        ltp_model: LTP 模型实例
        hit_stopwords: 哈工大停词表
    
    返回：
        Tuple[List[Dict[str, Any]], Set[str]]: (LTP 分析结果列表, 净词库集合)
    """
    all_ltp_results = []
    all_cleaned_words = set()
    
    # 遍历所有法条进行处理
    for article_idx, article in enumerate(tqdm(articles, desc="LTP处理法条", unit="条"), start=1):
        # 提取条款编号
        article_no = extract_article_number(article)
        if not article_no:
            article_no = str(article_idx)
        
        # 转换中文数字（金额、日期）
        converted_text = convert_amounts_and_dates(article)
        
        # 提取数字
        numbers = extract_numbers(converted_text)
        for num in numbers:
            all_cleaned_words.add(num)
        
        # 将法条分割成句子
        sentences = split_sentences(converted_text)
        
        # 处理每个句子
        for sent_idx, sentence in enumerate(sentences, start=1):
            if not sentence.strip():
                continue
            
            try:
                # 使用 LTP 处理句子
                output = ltp_model.pipeline([sentence], tasks=["cws", "pos", "ner", "srl", "dep", "sdp"])
                
                # 处理输出结果
                sentence_results = process_ltp_output(output, sent_idx, article_no)
                all_ltp_results.extend(sentence_results)
                
                # 提取分词结果并清洗（用于生成 clean_words2）
                if output.cws and len(output.cws) > 0:
                    words = output.cws[0]
                    for word in words:
                        word = word.strip()
                        if not word:
                            continue
                        # 跳过停用词
                        if word in hit_stopwords:
                            continue
                        # 跳过纯标点符号
                        if re.match(r'^[^\w\u4e00-\u9fa5]+$', word):
                            continue
                        # 保留有效词汇
                        if re.search(r'[\u4e00-\u9fa5a-zA-Z0-9]', word):
                            # 跳过纯数字（已在上面提取）
                            if not re.match(r'^\d+\.?\d*$', word):
                                all_cleaned_words.add(word)
            
            except Exception as e:
                print(f"处理句子时出错（条款{article_no}，句子{sent_idx}）: {e}")
                continue
    
    return all_ltp_results, all_cleaned_words


def save_articles_to_csv(articles: List[str], output_path: Path) -> None:
    """
    将法条列表保存为CSV文件
    
    参数：
        articles: 法条列表
        output_path: 输出文件夹路径
    """
    csv_file = output_path / "articles.csv"
    
    with open(csv_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['序号', '法条'])
        
        # 写入法条数据
        for idx, article in enumerate(tqdm(articles, desc="保存法条CSV", unit="条"), start=1):
            writer.writerow([idx, article])
    
    print(f"✓ 法条CSV文件已保存: {csv_file}")


def save_words_to_csv(words: Set[str], output_path: Path) -> None:
    """
    将净词库保存为CSV文件
    
    参数：
        words: 净词库集合
        output_path: 输出文件夹路径
    """
    csv_file = output_path / "cleaned_words.csv"
    
    # 将集合转换为排序后的列表
    sorted_words = sorted(words, key=lambda x: (
        # 先按是否为数字排序（数字在前）
        not re.match(r'^\d+\.?\d*$', x),
        # 再按字符串排序
        x
    ))
    
    with open(csv_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['序号', '词汇'])
        
        # 写入词汇数据
        for idx, word in enumerate(tqdm(sorted_words, desc="保存词汇CSV", unit="词"), start=1):
            writer.writerow([idx, word])
    
    print(f"✓ 净词库CSV文件已保存: {csv_file}")
    print(f"✓ 共 {len(sorted_words)} 个唯一词汇")


def save_ltp_results_to_csv(ltp_results: List[Dict[str, Any]], output_path: Path) -> None:
    """
    将 LTP 完整分析结果保存为CSV文件
    
    参数：
        ltp_results: LTP 分析结果列表
        output_path: 输出文件夹路径
    """
    csv_file = output_path / "ltpout" / "ltp_analysis_results.csv"
    
    # 确保输出文件夹存在
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 定义表头
    fieldnames = ['Article_No', 'Sentence_ID', 'Word_Idx', 'Word', 'POS', 'NER', 
                  'Dep_Head', 'Dep_Label', 'SRL_Tags', 'SDP_Label']
    
    with open(csv_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        # 写入表头
        writer.writeheader()
        
        # 写入数据
        for record in tqdm(ltp_results, desc="保存LTP分析结果CSV", unit="条"):
            writer.writerow(record)
    
    print(f"✓ LTP分析结果CSV文件已保存: {csv_file}")
    print(f"✓ 共 {len(ltp_results)} 条记录")


def save_clean_words2_to_csv(words: Set[str], output_path: Path) -> None:
    """
    将使用 LTP 分词和哈工大停词表的净词库保存为CSV文件
    
    参数：
        words: 净词库集合
        output_path: 输出文件夹路径
    """
    csv_file = output_path / "ltpout" / "clean_words2.csv"
    
    # 确保输出文件夹存在
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 将集合转换为排序后的列表
    sorted_words = sorted(words, key=lambda x: (
        # 先按是否为数字排序（数字在前）
        not re.match(r'^\d+\.?\d*$', x),
        # 再按字符串排序
        x
    ))
    
    with open(csv_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['序号', '词汇'])
        
        # 写入词汇数据
        for idx, word in enumerate(tqdm(sorted_words, desc="保存词汇CSV2", unit="词"), start=1):
            writer.writerow([idx, word])
    
    print(f"✓ 净词库CSV文件2已保存: {csv_file}")
    print(f"✓ 共 {len(sorted_words)} 个唯一词汇")


if __name__ == "__main__":
    # ==================== 输入输出配置 ====================
    input_filename = "行政处罚法全文.txt"
    input_dir = "input"
    output_dir = "output"
    
    # ==================== 主处理流程 ====================
    print("=" * 60)
    print("法律文本清洗和预处理系统")
    print("=" * 60)
    
    # 步骤1：检查并创建文件夹
    input_path, output_path = setup_folders(input_dir, output_dir)
    
    # 步骤2：读取输入文件
    input_file = input_path / input_filename
    if not input_file.exists():
        print(f"错误：找不到输入文件 {input_file}")
        exit(1)
    
    print(f"\n正在读取文件: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        full_text = f.read()
    print(f"✓ 文件读取完成，共 {len(full_text)} 个字符")
    
    # 步骤3：拆分法条
    print("\n正在拆分法条...")
    articles = split_articles(full_text)
    print(f"✓ 共拆分出 {len(articles)} 条法条")
    
    # 步骤4：处理法条（数字转换、分词、清洗）
    print("\n正在处理法条...")
    processed_articles, cleaned_words = process_articles(articles)
    
    # 步骤5：保存结果到CSV文件
    print("\n正在保存结果...")
    save_articles_to_csv(processed_articles, output_path)
    save_words_to_csv(cleaned_words, output_path)
    
    # ==================== LTP 处理流程 ====================
    print("\n" + "=" * 60)
    print("LTP 处理流程")
    print("=" * 60)
    
    # 步骤1：创建 ltpout 文件夹
    ltpout_path = output_path / "ltpout"
    ltpout_path.mkdir(parents=True, exist_ok=True)
    print(f"✓ LTP输出文件夹: {ltpout_path}")
    
    # 步骤2：加载哈工大停词表
    print("\n正在加载哈工大停词表...")
    hit_stopwords = load_hit_stopwords()
    
    # 步骤3：初始化 LTP 模型
    print("\n正在初始化 LTP 模型（Small）...")
    try:
        ltp = LTP("LTP/small")  # 加载 Small 模型
        
        # 将模型移动到 GPU 上（如果可用）
        if torch.cuda.is_available():
            print("✓ 检测到 GPU，使用 GPU 加速")
            ltp.to("cuda")
        else:
            print("✓ 使用 CPU 模式")
        
        print("✓ LTP 模型加载完成")
    except Exception as e:
        print(f"错误：LTP 模型加载失败: {e}")
        print("请确保已安装 ltp: pip install -U ltp ltp-core ltp-extension")
        exit(1)
    
    # 步骤4：使用 LTP 处理法条
    print("\n正在使用 LTP 处理法条...")
    try:
        ltp_results, cleaned_words2 = process_articles_with_ltp(articles, ltp, hit_stopwords)
        print(f"✓ LTP 处理完成，共处理 {len(ltp_results)} 个词")
    except Exception as e:
        print(f"错误：LTP 处理失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # 步骤5：保存 LTP 处理结果
    print("\n正在保存 LTP 处理结果...")
    save_ltp_results_to_csv(ltp_results, output_path)
    save_clean_words2_to_csv(cleaned_words2, output_path)
    
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)


