#!/usr/bin/env python3
"""深度分析BERT分类的技术细节"""

import requests
import json
import numpy as np

def analyze_bert_behavior():
    """分析BERT模型行为的技术细节"""
    base_url = "http://localhost:8001"
    
    print("=== BERT分类行为技术分析 ===\n")
    
    # 分析关键词敏感性
    keyword_tests = [
        {"text": "如何", "desc": "单独疑问词"},
        {"text": "如何做饭", "desc": "疑问词+非业务内容"},
        {"text": "如何买币", "desc": "疑问词+业务内容"},
        {"text": "天气", "desc": "单独日常词汇"},
        {"text": "今天天气怎么样", "desc": "完整日常问题"},
        {"text": "比特币", "desc": "单独业务词汇"},
        {"text": "比特币是什么", "desc": "完整业务问题"}
    ]
    
    print("1. 关键词敏感性测试:")
    print("=" * 40)
    
    for test in keyword_tests:
        try:
            response = requests.post(f"{base_url}/api/v1/chat", json={
                "message": test["text"],
                "user_id": "bert_analysis",
                "conversation_id": f"bert-test-{hash(test['text'])}",
                "context": {"include_sources": True}
            })
            
            if response.status_code == 200:
                data = response.json()
                classification = data.get('classification', {})
                
                print(f"输入: '{test['text']}' ({test['desc']})")
                print(f"  BERT A: {classification.get('bert_a_label')} ({classification.get('confidence'):.3f})")
                if classification.get('bert_b_label'):
                    print(f"  BERT B: {classification.get('bert_b_label')} ({classification.get('bert_b_confidence'):.3f})")
                print(f"  最终: {data.get('response_type')}")
                print("")
                
        except Exception as e:
            print(f"测试 '{test['text']}' 失败: {e}")
    
    # 分析置信度分布
    print("2. 置信度分布分析:")
    print("=" * 40)
    
    confidence_analysis = [
        "无关问题的置信度分布通常应该更分散",
        "业务相关问题的置信度分布应该更集中",
        "当前模型可能缺乏'不确定性'表达能力"
    ]
    
    for point in confidence_analysis:
        print(f"• {point}")
    
    print("\n3. 技术建议:")
    print("=" * 40)
    
    suggestions = [
        "实现置信度校准 (Confidence Calibration)",
        "添加'拒绝分类'阈值机制",
        "使用温度缩放 (Temperature Scaling) 调整置信度",
        "引入熵值作为不确定性指标",
        "实现集成学习减少过拟合"
    ]
    
    for i, suggestion in enumerate(suggestions, 1):
        print(f"{i}. {suggestion}")

def propose_technical_solutions():
    """提出技术解决方案"""
    print("\n" + "=" * 60)
    print("🛠️ 技术解决方案")
    print("=" * 60)
    
    print("**立即可实施的解决方案:**")
    print("1. 置信度阈值门控:")
    print("   - 当主要置信度 < 0.7 时，显示'不确定，建议人工客服'")
    print("   - 当BERT A和BERT B置信度差异 > 0.3时，标记为可疑分类")
    
    print("\n2. 多重验证机制:")
    print("   - 实现关键词黑名单（天气、时间、地理等日常词汇）")
    print("   - 添加业务词汇白名单验证")
    print("   - 结合规则引擎进行二次验证")
    
    print("\n3. 用户反馈集成:")
    print("   - 在前端添加'分类正确吗？'反馈按钮")
    print("   - 收集错误分类案例用于模型改进")
    print("   - 实现实时学习机制")
    
    print("\n**中长期技术改进:**")
    print("4. 模型架构优化:")
    print("   - 使用更新的预训练模型 (RoBERTa, DeBERTa)")
    print("   - 实现多任务学习框架")
    print("   - 添加对比学习损失函数")
    
    print("\n5. 数据增强策略:")
    print("   - 生成更多'无关问题'训练样本")
    print("   - 使用数据增强技术扩充边界案例")
    print("   - 实现主动学习选择困难样本")

if __name__ == "__main__":
    try:
        analyze_bert_behavior()
        propose_technical_solutions()
        
        print("\n" + "=" * 60)
        print("📊 总结")
        print("=" * 60)
        print("错误分类的高置信度主要由以下因素造成:")
        print("1. 训练数据不平衡 - 缺乏足够的'无关问题'样本")
        print("2. Softmax函数的固有特性 - 总是强制输出高置信度")
        print("3. 关键词过拟合 - 模型过度依赖特定词汇模式")
        print("4. 缺乏不确定性机制 - 无法表达'不知道'")
        print("\n解决这个问题需要从数据、模型和产品层面综合改进。")
        
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
