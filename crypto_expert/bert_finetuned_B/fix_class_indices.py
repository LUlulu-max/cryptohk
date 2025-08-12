#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修正类别索引脚本
将数据中的类别索引重新映射到0-29的范围内
"""

import json
import os

def fix_class_indices():
    """修正类别索引"""
    
    # 读取原始数据
    input_file = '30_class_classification_results.json'
    output_file = '30_class_classification_results_fixed.json'
    
    print(f"读取数据文件: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"原始数据总消息数: {data['total_messages']}")
    print(f"分类结果数: {len(data['classifications'])}")
    
    # 统计原始类别分布
    original_indices = [item['new_class_index'] for item in data['classifications']]
    unique_indices = sorted(set(original_indices))
    print(f"原始类别索引: {unique_indices}")
    
    # 创建映射关系
    # 将现有的类别索引映射到0-29范围
    index_mapping = {}
    new_index = 0
    
    for old_index in unique_indices:
        index_mapping[old_index] = new_index
        new_index += 1
    
    print(f"类别索引映射: {index_mapping}")
    
    # 创建类别名称映射
    class_names = {
        0: "phone call",
        1: "USDT Cleanliness Verification", 
        2: "USDT Source Verification",
        3: "Stablecoin Ordinance Impact",
        4: "Wallet Seed Phrase Management",
        5: "Tainted USDT Handling",
        6: "Crypto Interest",
        7: "Wallet Transfer Guidance",
        8: "Account Opening Procedure",
        9: "Wallet Type Comparison",
        10: "24-hour Store Address",
        11: "Branch Locations and Operating Hours",
        12: "Purchase Limit Clarification",
        13: "Minimum Deposit Clarification",
        14: "Specific Coin Availability",
        15: "Transaction Fee",
        16: "Cryptocurrency Transaction Inquiry",
        17: "Deposit Source Clarification",
        18: "Deposit and Withdrawal Services",
        19: "Online Bank Transfer Inquiry",
        20: "Trading Process",
        21: "Wallet Setup",
        22: "Payment Inquiry",
        23: "Group Chat",
        24: "Cold Wallet Type&Price",
        25: "Network Support",
        26: "Rate Inquiry",
        27: "Exchange Details",
        28: "Reservation Requirement",
        29: "Make a Reservation"
    }
    
    # 修正数据
    fixed_classifications = []
    
    for item in data['classifications']:
        old_index = item['new_class_index']
        new_index = index_mapping[old_index]
        
        # 创建修正后的项目
        fixed_item = {
            "text": item['text'],
            "original_label": item['original_label'],
            "new_class_index": new_index,
            "new_class_name": class_names[new_index],
            "confidence": item['confidence']
        }
        
        fixed_classifications.append(fixed_item)
    
    # 创建修正后的数据
    fixed_data = {
        "total_messages": data['total_messages'],
        "classifications": fixed_classifications
    }
    
    # 验证修正结果
    new_indices = [item['new_class_index'] for item in fixed_classifications]
    unique_new_indices = sorted(set(new_indices))
    print(f"修正后类别索引: {unique_new_indices}")
    print(f"类别数量: {len(unique_new_indices)}")
    
    # 统计original_label分布
    original_labels = [item['original_label'] for item in fixed_classifications]
    label_0_indices = [item['new_class_index'] for item in fixed_classifications if item['original_label'] == 0]
    label_1_indices = [item['new_class_index'] for item in fixed_classifications if item['original_label'] == 1]
    
    print(f"Original Label 0 的类别范围: {min(label_0_indices)}-{max(label_0_indices)}")
    print(f"Original Label 1 的类别范围: {min(label_1_indices)}-{max(label_1_indices)}")
    
    # 保存修正后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(fixed_data, f, ensure_ascii=False, indent=2)
    
    print(f"修正后的数据已保存到: {output_file}")
    print(f"修正后的数据总消息数: {fixed_data['total_messages']}")
    print(f"修正后的分类结果数: {len(fixed_data['classifications'])}")
    
    return output_file

if __name__ == "__main__":
    fix_class_indices() 