#!/usr/bin/env python3
"""分析错误分类和高置信度的原因"""

import requests
import json

def analyze_misclassification():
    """分析错误分类的原因"""
    base_url = "http://localhost:8001"
    
    print("=== 错误分类原因分析 ===\n")
    
    # 容易被错误分类的测试用例
    problematic_cases = [
        {
            "question": "今天天气怎么样",
            "expected_category": "SET_C (无关问题)",
            "expected_response_type": "thank_you"
        },
        {
            "question": "现在几点了", 
            "expected_category": "SET_C (无关问题)",
            "expected_response_type": "thank_you"
        },
        {
            "question": "如何做饭",
            "expected_category": "SET_C (无关问题)", 
            "expected_response_type": "thank_you"
        },
        {
            "question": "明天会下雨吗",
            "expected_category": "SET_C (无关问题)",
            "expected_response_type": "thank_you"
        },
        {
            "question": "北京在哪里",
            "expected_category": "SET_C (无关问题)",
            "expected_response_type": "thank_you"
        },
        {
            "question": "我想买一辆汽车",
            "expected_category": "SET_C (无关问题)",
            "expected_response_type": "thank_you"
        },
        {
            "question": "如何学习英语",
            "expected_category": "SET_C (无关问题)",
            "expected_response_type": "thank_you"
        }
    ]
    
    misclassifications = []
    
    for i, case in enumerate(problematic_cases, 1):
        print(f"{i}. 测试问题: '{case['question']}'")
        print(f"   期望分类: {case['expected_category']}")
        print(f"   期望响应: {case['expected_response_type']}")
        
        try:
            response = requests.post(f"{base_url}/api/v1/chat", json={
                "message": case['question'],
                "user_id": "misclassification_test",
                "conversation_id": f"misclass-test-{i}",
                "context": {"include_sources": True}
            })
            
            if response.status_code == 200:
                data = response.json()
                
                classification = data.get('classification', {})
                response_type = data.get('response_type')
                confidence = data.get('confidence')
                
                # 判断是否错误分类
                is_misclassified = response_type != case['expected_response_type']
                
                print(f"   实际分类: {classification.get('question_type')} ({response_type})")
                print(f"   主要置信度: {confidence}")
                print(f"   BERT A置信度: {classification.get('confidence')}")
                print(f"   BERT A标签: {classification.get('bert_a_label')}")
                
                if classification.get('bert_b_confidence'):
                    print(f"   BERT B置信度: {classification.get('bert_b_confidence')}")
                    print(f"   BERT B标签: {classification.get('bert_b_label')}")
                
                if is_misclassified:
                    print(f"   ❌ 错误分类！高置信度: {confidence:.3f}")
                    misclassifications.append({
                        'question': case['question'],
                        'expected': case['expected_response_type'],
                        'actual': response_type,
                        'confidence': confidence,
                        'bert_a_confidence': classification.get('confidence'),
                        'bert_a_label': classification.get('bert_a_label'),
                        'bert_b_confidence': classification.get('bert_b_confidence'),
                        'bert_b_label': classification.get('bert_b_label')
                    })
                else:
                    print(f"   ✅ 分类正确")
                
            else:
                print(f"   ✗ API调用失败: {response.status_code}")
                
        except Exception as e:
            print(f"   ✗ 异常: {e}")
        
        print("")
    
    # 分析错误分类模式
    if misclassifications:
        print("=" * 60)
        print("🔍 错误分类模式分析")
        print("=" * 60)
        
        print(f"\n总共发现 {len(misclassifications)} 个错误分类案例:\n")
        
        for i, error in enumerate(misclassifications, 1):
            print(f"{i}. 问题: '{error['question']}'")
            print(f"   期望: {error['expected']} → 实际: {error['actual']}")
            print(f"   置信度: {error['confidence']:.3f}")
            print(f"   BERT A: {error['bert_a_label']} ({error['bert_a_confidence']:.3f})")
            if error['bert_b_label']:
                print(f"   BERT B: {error['bert_b_label']} ({error['bert_b_confidence']:.3f})")
            print("")
        
        # 分析错误分类原因
        print("🧐 可能的错误分类原因:")
        print("1. **训练数据偏差**:")
        print("   - BERT模型可能在训练时接触了类似的问题并错误标记")
        print("   - 训练数据中'无关问题'样本可能不够充分")
        
        print("\n2. **词汇相似性混淆**:")
        print("   - '如何'等词汇在加密货币问题中频繁出现")
        print("   - 模型可能过度关注某些关键词而忽略上下文")
        
        print("\n3. **类别边界模糊**:")
        print("   - SET_C(无关问题)和其他类别的边界定义可能不够清晰")
        print("   - 模型难以区分'一般咨询'和'无关问题'")
        
        print("\n4. **高置信度假象**:")
        print("   - Softmax输出可能在错误分类时仍然产生高置信度")
        print("   - 模型过度自信，缺乏不确定性表示")
        
        # 分析具体的错误模式
        bert_a_labels = [error['bert_a_label'] for error in misclassifications]
        from collections import Counter
        label_counts = Counter(bert_a_labels)
        
        print(f"\n5. **错误分类的BERT A标签分布**:")
        for label, count in label_counts.items():
            print(f"   - {label}: {count} 次")
        
    return misclassifications

def suggest_improvements(misclassifications):
    """基于错误分析提出改进建议"""
    print("\n" + "=" * 60)
    print("💡 改进建议")
    print("=" * 60)
    
    print("1. **短期解决方案**:")
    print("   - 添加置信度阈值检查: 当confidence < 0.7时显示'不确定'提示")
    print("   - 实现多模型投票机制: 结合多个分类器的结果")
    print("   - 增加人工审核: 对高置信度但可疑的分类进行人工验证")
    
    print("\n2. **中期改进**:")
    print("   - 重新标记训练数据: 特别关注边界模糊的案例")
    print("   - 增加'无关问题'训练样本: 覆盖更多日常生活场景")
    print("   - 实现主动学习: 从用户反馈中学习正确分类")
    
    print("\n3. **长期优化**:")
    print("   - 使用更大的预训练模型: 如更新版本的BERT或其他Transformer")
    print("   - 实现上下文感知分类: 考虑对话历史信息")
    print("   - 建立分类置信度校准机制: 使置信度更准确反映实际准确性")
    
    print("\n4. **监控和评估**:")
    print("   - 建立分类准确性监控系统")
    print("   - 定期评估模型在新数据上的表现") 
    print("   - 收集用户反馈来识别分类错误")

if __name__ == "__main__":
    try:
        misclassifications = analyze_misclassification()
        suggest_improvements(misclassifications)
        
        print(f"\n✅ 分析完成 - 发现 {len(misclassifications)} 个错误分类案例")
        
    except requests.exceptions.ConnectionError:
        print("✗ 无法连接到API服务")
        print("请确认Docker服务正在运行")
    except Exception as e:
        print(f"✗ 分析过程中出现错误: {e}")
