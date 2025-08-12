import json

# 标准类别映射
STANDARD_MAPPING = {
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

def check_class_names(file_path):
    print("开始检查类别名称...")
    
    try:
        # 读取JSON文件
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            # 移除可能的BOM标记
            if content.startswith('\ufeff'):
                content = content[1:]
            data = json.loads(content)
    except Exception as e:
        print(f"读取文件时出错: {e}")
        return
    
    if not isinstance(data, dict) or 'classifications' not in data:
        print(f"错误：数据格式不正确。应该包含 'classifications' 字段")
        return
    
    classifications = data['classifications']
    total_count = len(classifications)
    print(f"读取到 {total_count} 条记录")
    
    # 用于存储不匹配信息
    mismatches = {}
    mismatch_count = 0
    
    # 检查每个条目
    for i, item in enumerate(classifications):
        try:
            idx = item.get("new_class_index")
            name = item.get("new_class_name")
            text = item.get("text", "")[:50]  # 只取前50个字符
            
            if idx is not None and name is not None:
                expected_name = STANDARD_MAPPING.get(idx)
                if expected_name != name:
                    mismatch_count += 1
                    key = (idx, name, expected_name)
                    if key not in mismatches:
                        mismatches[key] = {
                            "count": 1,
                            "examples": [text]
                        }
                    else:
                        mismatches[key]["count"] += 1
                        if len(mismatches[key]["examples"]) < 3:  # 最多保存3个例子
                            mismatches[key]["examples"].append(text)
        except Exception as e:
            print(f"处理第 {i} 条记录时出错: {e}")
            continue
    
    # 打印检查结果
    print(f"\n总共检查了 {total_count} 条记录")
    print(f"发现 {mismatch_count} 条不匹配记录")
    
    if mismatch_count > 0:
        print("\n不匹配详情:")
        
        # 按类别索引排序显示不匹配
        sorted_mismatches = sorted(mismatches.items(), key=lambda x: x[0][0])
        for (idx, current_name, expected_name), info in sorted_mismatches:
            print(f"\n类别 {idx}:")
            print(f"  当前名称: {current_name}")
            print(f"  应该为: {expected_name}")
            print(f"  出现次数: {info['count']}")
            print("  示例文本:")
            for i, example in enumerate(info["examples"], 1):
                print(f"    {i}. {example}")

if __name__ == "__main__":
    check_class_names("30_class_classification_results.json")