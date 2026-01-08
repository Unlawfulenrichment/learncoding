#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律文本清洗和预处理系统

功能描述：
    本模块用于对法律文本进行清洗和预处理，主要包括：
    1. 将法律全文按"第*条"拆分为独立法条
    2. 将中文数字（日期、金额等）转换为阿拉伯数字
    3. 对法条进行中文分词
    3.1 使用thuocl_law进行分词
    3.2 使用hit_stopwords进行停用词过滤
    4. 清洗停用词、标点符号和特殊字符
    5. 生成净词库并去重
    6. 输出为CSV格式文件

输入：
    - input/行政处罚法全文.txt: 法律全文文本文件（UTF-8编码）

输出：
    - output/articles1.csv: 法条列表（序号、法条内容）
    - output/cleaned_words1.csv: 净词库（序号、词汇）

注意：
    - 本版本使用清华大学法律专业词典（THUOCL_law.txt）进行分词
    - 本版本使用哈工大停用词库（hit_stopwords.txt）进行停用词过滤

作者：Auto
日期：202601014
"""

import os
import re
import csv
import jieba
from pathlib import Path
from tqdm import tqdm
from typing import List, Set, Tuple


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
    包含常见中文停用词、标点符号、法律文本停用词以及哈工大停用词库
    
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
    
    # 加载哈工大停用词库
    hit_stopwords = set()
    base_dir = Path(__file__).parent.absolute()
    hit_stopwords_file = base_dir / "分词停词表" / "hit_stopwords.txt"
    try:
        if hit_stopwords_file.exists():
            with open(hit_stopwords_file, 'r', encoding='utf-8') as f:
                for line in f:
                    # 去除每行的空白字符，跳过空行
                    word = line.strip()
                    if word:
                        hit_stopwords.add(word)
            print(f"✓ 已加载哈工大停用词库: {len(hit_stopwords)} 个停用词")
        else:
            print(f"警告：未找到哈工大停用词库文件 {hit_stopwords_file}")
    except Exception as e:
        print(f"警告：加载哈工大停用词库时出错: {e}")
    
    # 合并所有停用词
    all_stopwords = common_stopwords | punctuation | legal_stopwords | hit_stopwords
    
    return all_stopwords


# 模块级别的标志，用于确保法律专业词典只加载一次
_thuocl_dict_loaded = False


def segment_text(text: str) -> List[str]:
    """
    对文本进行中文分词
    使用清华大学法律专业词典（THUOCL_law.txt）增强分词效果
    
    参数：
        text: 待分词的文本
    
    返回：
        List[str]: 分词结果列表
    """
    global _thuocl_dict_loaded
    
    # 加载清华大学法律专业词典（仅加载一次）
    if not _thuocl_dict_loaded:
        base_dir = Path(__file__).parent.absolute()
        dict_file = base_dir / "分词停词表" / "THUOCL_law.txt"
        try:
            if dict_file.exists():
                jieba.load_userdict(str(dict_file))
                print(f"✓ 已加载法律专业词典: {dict_file}")
            else:
                print(f"警告：未找到法律专业词典文件 {dict_file}，将使用默认分词")
        except Exception as e:
            print(f"警告：加载法律专业词典时出错: {e}，将使用默认分词")
        _thuocl_dict_loaded = True
    
    # 使用jieba进行分词（已加载法律专业词典）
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


def save_articles_to_csv(articles: List[str], output_path: Path) -> None:
    """
    将法条列表保存为CSV文件
    
    参数：
        articles: 法条列表
        output_path: 输出文件夹路径
    """
    csv_file = output_path / "articles1.csv"
    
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
    csv_file = output_path / "cleaned_words1.csv"
    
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
    
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)


