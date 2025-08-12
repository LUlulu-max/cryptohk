#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查30类分类数据的分布情况
"""

import json
from collections import Counter

def check_class_distribution():
    """检查类别分布"""
    try:
        # 加载数据
        with open('30_class_classification_results.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取所有类别索引
        indices = [item['new_class_index'] for item in data['classifications']]
        counter = Counter(indices)
        
        print("=== 30类分类数据分布检查 ===")
        print(f"总样本数: {len(indices)}")
        print(f"实际类别数: {len(counter)}")
        print(f"类别范围: {min(indices)} - {max(indices)}")
        
        print("\n=== 各类别样本数量 ===")
        for i in range(30):
            count = counter.get(i, 0)
            print(f"类别{i}: {count}个样本")
        
        # 检查缺失的类别
        missing = [i for i in range(30) if i not in counter]
        print(f"\n缺失的类别: {missing}")
        
        # 显示有样本的类别
        present = sorted(counter.keys())
        print(f"有样本的类别: {present}")
        
        # 统计original_label分布
        original_labels = [item['original_label'] for item in data['classifications']]
        original_counter = Counter(original_labels)
        print(f"\nOriginal Label分布: {dict(original_counter)}")
        
        return counter, missing
        
    except Exception as e:
        print(f"检查失败: {e}")
        return None, None

if __name__ == "__main__":
    check_class_distribution() 