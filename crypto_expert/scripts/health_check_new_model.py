#!/usr/bin/env python3
"""
健康检查脚本 - 验证新训练的BERT A模型
"""

import os
import sys
import json
import requests
import time
from datetime import datetime

def test_model_health():
    """测试模型健康状况"""
    print("=== BERT模型健康检查 ===")
    print(f"检查时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 测试用例 - 涵盖四个类别
    test_cases = [
        {
            "message": "如何进行比特币交易？",
            "expected_type": "trading_service",
            "description": "交易服务问题"
        },
        {
            "message": "什么是比特币？",
            "expected_type": "basic_crypto_knowledge", 
            "description": "基础加密货币知识"
        },
        {
            "message": "你好，请介绍一下你的功能",
            "expected_type": "general_inquiry",
            "description": "一般询问"
        },
        {
            "message": "今天天气怎么样？",
            "expected_type": "unrelated_questions",
            "description": "不相关问题"
        },
        {
            "message": "如何购买以太坊？",
            "expected_type": "trading_service",
            "description": "以太坊交易问题"
        }
    ]
    
    api_url = "http://localhost:8001/api/v1/chat"
    
    # 检查API可用性
    try:
        health_response = requests.get("http://localhost:8001/api/v1/health", timeout=5)
        if health_response.status_code == 200:
            print("✓ API服务运行正常")
        else:
            print(f"⚠ API健康检查失败: {health_response.status_code}")
            return False
    except Exception as e:
        print(f"✗ API服务不可用: {e}")
        return False
    
    print("\n=== 分类测试 ===")
    
    results = []
    correct_predictions = 0
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {test_case['description']}")
        print(f"输入: {test_case['message']}")
        print(f"期望分类: {test_case['expected_type']}")
        
        try:
            payload = {
                "message": test_case["message"],
                "user_id": f"health_check_{i}",
                "conversation_id": f"health_check_{i}"
            }
            
            response = requests.post(
                api_url, 
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                
                if "classification" in data:
                    classification = data["classification"]
                    predicted_type = classification.get("question_type", "未知")
                    confidence = classification.get("confidence", 0)
                    
                    print(f"实际分类: {predicted_type}")
                    print(f"置信度: {confidence:.4f}")
                    
                    # 检查分类是否正确
                    is_correct = predicted_type == test_case["expected_type"]
                    if is_correct:
                        correct_predictions += 1
                        print("✓ 分类正确")
                    else:
                        print("✗ 分类错误")
                    
                    results.append({
                        "test_case": test_case,
                        "predicted_type": predicted_type,
                        "confidence": confidence,
                        "is_correct": is_correct,
                        "response_data": data
                    })
                else:
                    print("✗ 响应中缺少分类信息")
                    results.append({
                        "test_case": test_case,
                        "error": "缺少分类信息",
                        "response_data": data
                    })
            else:
                print(f"✗ API请求失败: {response.status_code}")
                print(f"错误信息: {response.text}")
                results.append({
                    "test_case": test_case,
                    "error": f"API错误: {response.status_code}"
                })
                
        except Exception as e:
            print(f"✗ 请求异常: {e}")
            results.append({
                "test_case": test_case,
                "error": str(e)
            })
    
    # 总结结果
    print(f"\n=== 测试总结 ===")
    print(f"总测试数: {len(test_cases)}")
    print(f"正确分类: {correct_predictions}")
    print(f"准确率: {correct_predictions/len(test_cases)*100:.2f}%")
    
    # 保存详细结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = f"health_check_results_{timestamp}.json"
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_tests": len(test_cases),
            "correct_predictions": correct_predictions,
            "accuracy": correct_predictions/len(test_cases),
            "results": results
        }, f, ensure_ascii=False, indent=2)
    
    print(f"详细结果已保存到: {results_file}")
    
    return correct_predictions >= len(test_cases) * 0.6  # 至少60%准确率

def check_model_files():
    """检查模型文件是否存在"""
    print("\n=== 模型文件检查 ===")
    
    required_files = [
        "bert_finetuned_A/classification_model/final/config.json",
        "bert_finetuned_A/classification_model/final/model.safetensors",
        "bert_finetuned_A/classification_model/final/tokenizer.json",
        "bert_finetuned_A/classification_model/final/tokenizer_config.json"
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"✓ {file_path} ({file_size:.2f}MB)")
        else:
            print(f"✗ {file_path} - 文件不存在")
            all_exist = False
    
    return all_exist

def main():
    """主函数"""
    print("开始BERT模型健康检查...")
    
    # 检查模型文件
    if not check_model_files():
        print("✗ 模型文件检查失败")
        return False
    
    # 等待服务启动
    print("\n等待服务启动...")
    time.sleep(5)
    
    # 测试模型健康
    if test_model_health():
        print("\n✓ 模型健康检查通过")
        return True
    else:
        print("\n✗ 模型健康检查失败")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
