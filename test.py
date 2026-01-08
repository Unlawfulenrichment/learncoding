#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键运行前端显示
运行此脚本将自动在浏览器中打开美观的前端页面
"""

import webbrowser
import os
import sys
from pathlib import Path

def open_frontend():
    """打开前端 HTML 页面"""
    # 获取当前脚本所在目录
    script_dir = Path(__file__).parent.absolute()
    html_file = script_dir / "index.html"
    
    # 检查 HTML 文件是否存在
    if not html_file.exists():
        print(f"错误：找不到 index.html 文件")
        print(f"请确保 {html_file} 存在")
        sys.exit(1)
    
    # 转换为文件 URL
    file_url = html_file.as_uri()
    
    # 在默认浏览器中打开
    print("正在打开浏览器...")
    print(f"文件路径: {html_file}")
    webbrowser.open(file_url)
    print("前端页面已在浏览器中打开！")
    print("如果浏览器没有自动打开，请手动打开以下文件：")
    print(f"  {html_file}")

if __name__ == "__main__":
    open_frontend()
