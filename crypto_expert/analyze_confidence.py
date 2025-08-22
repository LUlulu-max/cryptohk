#!/usr/bin/env python3
"""分析当前chatbot的confidence机制"""

import requests
import json
import time

def analyze_confidence_mechanism():
    """分析confidence机制"""
    base_url = "http://localhost:8001"  # 修正端口为8001
    
    print("=== Chatbot Confidence机制分析 ===\n")
    
    # 测试不同类型的问题和其confidence值
    test_cases = [
        {
            "name": "标准答案问题 (SET_A)",
            "message": "如何联系客服",
            "expected_type": "standard"
        },
        {
            "name": "交易服务问题 (SET_B)", 
            "message": "如何买币",
            "expected_type": "standard"
        },
        {
            "name": "无关问题 (SET_C)",
            "message": "今天天气怎么样",
            "expected_type": "thank_you"
        },
        {
            "name": "加密货币知识 (SET_D)",
            "message": "比特币的工作原理是什么",
            "expected_type": "rag"
        },
        {
            "name": "英文问题",
            "message": "What is Bitcoin",
            "expected_type": "rag"
        },
        {
            "name": "简体中文问题",
            "message": "以太坊安全吗",
            "expected_type": "rag"
        },
        {
            "name": "繁体中文问题",
            "message": "比特幣是什麼",
            "expected_type": "rag"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"{i}. {test_case['name']}")
        print(f"   问题: '{test_case['message']}'")
        
        try:
            response = requests.post(f"{base_url}/chat", json={
                "message": test_case['message'],
                "user_id": "confidence_test",
                "conversation_id": f"confidence-test-{i}",
                "context": {"include_sources": True}
            })
            
            if response.status_code == 200:
                data = response.json()
                
                # 分析confidence相关信息
                confidence = data.get('confidence')
                response_type = data.get('response_type')
                classification = data.get('classification', {})
                
                print(f"   ✓ 成功 (状态码: {response.status_code})")
                print(f"   响应类型: {response_type}")
                print(f"   主要置信度: {confidence}")
                
                if classification:
                    print(f"   分类信息:")
                    print(f"     - 问题类型: {classification.get('question_type')}")
                    print(f"     - BERT A置信度: {classification.get('confidence')}")
                    print(f"     - BERT A标签: {classification.get('bert_a_label')}")
                    if classification.get('bert_b_confidence'):
                        print(f"     - BERT B置信度: {classification.get('bert_b_confidence')}")
                        print(f"     - BERT B标签: {classification.get('bert_b_label')}")
                
                # 检查是否符合预期
                if response_type == test_case['expected_type']:
                    print(f"   ✓ 响应类型符合预期")
                else:
                    print(f"   ⚠ 响应类型不符合预期 (期望: {test_case['expected_type']})")
                
                print(f"   响应摘要: {data.get('response', '')[:80]}...")
                
            else:
                print(f"   ✗ 请求失败 (状态码: {response.status_code})")
                print(f"   错误: {response.text}")
        
        except Exception as e:
            print(f"   ✗ 请求异常: {e}")
        
        print("")
        time.sleep(1)
    
    # 分析confidence使用情况
    print("=== Confidence机制总结 ===")
    print("1. 主要confidence来源:")
    print("   - BERT A (4分类): 确定问题路由的confidence")
    print("   - BERT B (30分类): 用于标准答案问题的具体分类confidence")
    print("   - RAG检索: 基于向量相似度的relevance score")
    
    print("\n2. Confidence传递流程:")
    print("   - Pipeline分类器 -> 问题处理器 -> 响应对象 -> API返回")
    
    print("\n3. 前端显示:")
    print("   - 目前前端没有显示confidence信息")
    print("   - Confidence信息主要用于调试和日志")
    
    print("\n4. 改进建议:")
    print("   - 可以在前端显示confidence级别")
    print("   - 设置confidence阈值来提醒用户回答可能不准确")
    print("   - 低confidence时可以提供替代选项或人工客服")

def test_confidence_thresholds():
    """测试不同confidence阈值的表现"""
    print("\n=== Confidence阈值测试 ===")
    
    # 可以基于实际数据设置不同的阈值
    thresholds = {
        "high": 0.8,      # 高置信度
        "medium": 0.6,    # 中等置信度  
        "low": 0.4        # 低置信度
    }
    
    print("建议的confidence阈值:")
    for level, threshold in thresholds.items():
        print(f"  {level.upper()}: >= {threshold}")
        if level == "high":
            print("    -> 直接显示答案")
        elif level == "medium":
            print("    -> 显示答案 + 置信度提醒")
        else:
            print("    -> 显示答案 + 建议人工客服")

if __name__ == "__main__":
    try:
        analyze_confidence_mechanism()
        test_confidence_thresholds()
    except requests.exceptions.ConnectionError:
        print("✗ 无法连接到API服务，请确认Docker服务正在运行")
    except Exception as e:
        print(f"✗ 分析过程中出现错误: {e}")
