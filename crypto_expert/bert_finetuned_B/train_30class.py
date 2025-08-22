#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BERT多语言模型分类训练脚本
基于之前BERT分类结果进行进一步细分训练

分类逻辑：
1. 首先根据original_label进行粗分类：
   - original_label = 0: 非交易相关查询 (类别0-25)
   - original_label = 1: 交易相关查询 (类别26-29)

2. 然后在各自范围内进行细分类：
   
   original_label = 0 (非交易相关，类别0-25):
   - 0类：phone call
   - 1类：USDT Cleanliness Verification
   - 2类：USDT Source Verification
   - 3类：Stablecoin Ordinance Impact
   - 4类：Wallet Seed Phrase Management
   - 5类：Tainted USDT Handling
   - 6类：Crypto Interest
   - 7类：Wallet Transfer Guidance
   - 8类：Account Opening Procedure
   - 9类：Wallet Type Comparison
   - 10类：24-hour Store Address
   - 11类：Branch Locations and Operating Hours
   - 12类：Purchase Limit Clarification
   - 13类：Minimum Deposit Clarification
   - 14类：Specific Coin Availability
   - 15类：Transaction Fee
   - 16类：Cryptocurrency Transaction Inquiry
   - 17类：Deposit Source Clarification
   - 18类：Deposit and Withdrawal Services
   - 19类：Online Bank Transfer Inquiry
   - 20类：Trading Process
   - 21类：Wallet Setup
   - 22类：Payment Inquiry
   - 23类：Group Chat
   - 24类：Cold Wallet Type&Price
   - 25类：Network Support

   original_label = 1 (交易相关，类别26-29):
   - 26类：Rate Inquiry
   - 27类：Exchange Details
   - 28类：Reservation Requirement
   - 29类：Make a Reservation

数据格式：
{
  "text": "文本内容",
  "original_label": 0,  # 0=非交易相关, 1=交易相关
  "new_class_index": 22,  # 具体类别索引
  "new_class_name": "Payment Inquiry",
  "confidence": 0.8
}
"""

import json
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from datasets import Dataset
from collections import Counter
import os
import torch.nn as nn
import torch.nn.functional as F

def convert_numpy_types(obj):
    """转换numpy类型为Python原生类型，确保JSON可序列化"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

def validate_classification_logic(data):
    """验证分类逻辑是否正确"""
    print("验证分类逻辑...")
    errors = []
    
    for i, item in enumerate(data['classifications']):
        original_label = item['original_label']
        new_class_index = item['new_class_index']
        
        # 检查分类范围
        if original_label == 0 and not (0 <= new_class_index <= 25):
            errors.append(f"样本{i}: original_label=0但new_class_index={new_class_index}不在0-25范围内")
        elif original_label == 1 and not (26 <= new_class_index <= 29):
            errors.append(f"样本{i}: original_label=1但new_class_index={new_class_index}不在26-29范围内")
    
    if errors:
        print("发现分类逻辑错误:")
        for error in errors[:10]:  # 只显示前10个错误
            print(f"  {error}")
        if len(errors) > 10:
            print(f"  ... 还有{len(errors)-10}个错误")
        return False
    else:
        print("分类逻辑验证通过！")
        return True

class WeightedCrossEntropyLoss(nn.Module):
    """带类别权重的交叉熵损失函数"""
    def __init__(self, class_weights):
        super().__init__()
        self.class_weights = class_weights
        
    def forward(self, logits, labels):
        # 确保权重在正确的设备上
        device = logits.device
        if self.class_weights.device != device:
            self.class_weights = self.class_weights.to(device)
        return F.cross_entropy(logits, labels, weight=self.class_weights)

def freeze_layers(model, num_layers_to_freeze):
    """冻结BERT的指定层数"""
    print(f"冻结BERT的前{num_layers_to_freeze}层...")
    
    # 冻结embedding层
    if hasattr(model, 'bert') and hasattr(model.bert, 'embeddings'):
        for param in model.bert.embeddings.parameters():
            param.requires_grad = False
        print("已冻结embedding层")
    
    # 冻结encoder的前几层
    if hasattr(model, 'bert') and hasattr(model.bert, 'encoder'):
        for i, layer in enumerate(model.bert.encoder.layer):
            if i < num_layers_to_freeze:
                for param in layer.parameters():
                    param.requires_grad = False
                print(f"已冻结encoder层 {i}")
            else:
                for param in layer.parameters():
                    param.requires_grad = True
                print(f"已解冻encoder层 {i}")
    
    # 确保分类器层始终可训练
    if hasattr(model, 'classifier'):
        for param in model.classifier.parameters():
            param.requires_grad = True
        print("分类器层保持可训练状态")

def unfreeze_layers(model, num_layers_to_unfreeze):
    """逐步解冻BERT层"""
    print(f"解冻BERT的前{num_layers_to_unfreeze}层...")
    
    # 解冻embedding层
    if hasattr(model, 'bert') and hasattr(model.bert, 'embeddings'):
        for param in model.bert.embeddings.parameters():
            param.requires_grad = True
        print("已解冻embedding层")
    
    # 解冻encoder的前几层
    if hasattr(model, 'bert') and hasattr(model.bert, 'encoder'):
        for i, layer in enumerate(model.bert.encoder.layer):
            if i < num_layers_to_unfreeze:
                for param in layer.parameters():
                    param.requires_grad = True
                print(f"已解冻encoder层 {i}")
            else:
                for param in layer.parameters():
                    param.requires_grad = False
                print(f"保持冻结encoder层 {i}")

def calculate_class_weights(labels, method='inverse_frequency'):
    """计算类别权重"""
    label_counts = Counter(labels)
    total_samples = len(labels)
    
    if method == 'inverse_frequency':
        # 使用频率反比法
        weights = {}
        for label, count in label_counts.items():
            # 权重 = 总样本数 / (类别数 * 该类别的样本数)
            weights[label] = total_samples / (len(label_counts) * count)
        
        # 归一化权重
        max_weight = max(weights.values())
        weights = {label: weight / max_weight for label, weight in weights.items()}
        
    elif method == 'balanced':
        # 使用sklearn的balanced方法
        from sklearn.utils.class_weight import compute_class_weight
        unique_labels = sorted(label_counts.keys())
        weights_array = compute_class_weight('balanced', classes=unique_labels, y=labels)
        weights = {label: weight for label, weight in zip(unique_labels, weights_array)}
    
    print(f"类别权重计算 ({method}):")
    for label, weight in sorted(weights.items()):
        count = label_counts[label]
        print(f"  类别 {label}: 样本数={count}, 权重={weight:.4f}")
    
    return weights

class WeightedTrainer(Trainer):
    """使用加权损失函数的Trainer"""
    def __init__(self, *args, weighted_loss=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.weighted_loss = weighted_loss
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.weighted_loss is not None:
            # 确保权重在正确的设备上
            device = logits.device
            if self.weighted_loss.class_weights.device != device:
                self.weighted_loss.class_weights = self.weighted_loss.class_weights.to(device)
            loss = self.weighted_loss(logits, labels)
        else:
            loss = F.cross_entropy(logits, labels)
        
        return (loss, outputs) if return_outputs else loss

def main():
    print("开始加载数据...")
    
    # 加载30类分类结果数据
    data_file_path = 'C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_B/30_class_classification_results.json'
    print(f"尝试加载数据文件: {data_file_path}")
    with open(data_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"总消息数: {data['total_messages']}")
    print(f"分类结果数: {len(data['classifications'])}")

    # 验证分类逻辑
    if not validate_classification_logic(data):
        print("警告: 发现分类逻辑错误，但继续训练...")

    from augment_utils import augment_text
    
    # 提取文本和分类信息（带数据增强）
    texts = []
    labels = []
    class_indices = []
    class_names = []
    confidences = []
    original_labels = []

    print("\n执行数据增强...")
    for item in data['classifications']:
        # 对每个文本进行增强
        augmented_texts = augment_text(item['text'])
        for aug_text in augmented_texts:
            texts.append(aug_text)
            class_indices.append(item['new_class_index'])
            class_names.append(item['new_class_name'])
            confidences.append(item['confidence'])
            original_labels.append(item['original_label'])
            # 使用new_class_index作为标签
            labels.append(item['new_class_index'])
    
    # 验证数据一致性
    print(f"\n数据增强后的统计:")
    print(f"文本数量: {len(texts)}")
    print(f"标签数量: {len(labels)}")
    print(f"类别索引数量: {len(class_indices)}")
    
    if not (len(texts) == len(labels) == len(class_indices)):
        raise ValueError(f"数据不一致: texts={len(texts)}, labels={len(labels)}, class_indices={len(class_indices)}")
    
    # 显示增强后的样本示例
    print("\n增强后的样本示例:")
    for i in range(min(3, len(texts))):
        print(f"文本: {texts[i]}")
        print(f"标签: {labels[i]}")
        print(f"类别名: {class_names[i]}")
        print("---")
        
        # 根据original_label决定分类范围
        original_label = item['original_label']
        new_class_index = item['new_class_index']
        
        # 验证分类逻辑
        if original_label == 0:
            # original_label为0时，new_class_index应该在0-25范围内
            if not (0 <= new_class_index <= 25):
                print(f"警告: original_label=0但new_class_index={new_class_index}不在0-25范围内")
        elif original_label == 1:
            # original_label为1时，new_class_index应该在26-29范围内
            if not (26 <= new_class_index <= 29):
                print(f"警告: original_label=1但new_class_index={new_class_index}不在26-29范围内")
        
        # 标签已在数据增强循环中添加

    print(f"处理后的数据量: {len(texts)}")
    print(f"类别数量: {len(set(labels))}")
    print(f"类别范围: {min(labels)} - {max(labels)}")

    # 显示类别分布
    print("\n类别分布:")
    label_counter = Counter(labels)
    for label, count in label_counter.items():
        print(f"类别 {int(label)}: {int(count)} 条数据")

    # 显示详细的index分布
    print("\n详细index分布:")
    index_counter = Counter(class_indices)
    for index in sorted(index_counter.keys()):
        class_name = next(item['new_class_name'] for item in data['classifications'] if item['new_class_index'] == index)
        print(f"Index {int(index)} ({class_name}): {int(index_counter[index])} 条数据")

    # 验证分类逻辑
    print("\n验证分类逻辑:")
    print("="*80)
    
    # 统计original_label分布
    original_label_counter = Counter(original_labels)
    print(f"Original Label分布: {convert_numpy_types(dict(original_label_counter))}")
    
    # 统计new_class_index分布
    class_index_counter = Counter(class_indices)
    print(f"New Class Index分布: {convert_numpy_types(dict(class_index_counter))}")
    
    # 验证分类范围
    print("\n分类范围验证:")
    for original_label in [0, 1]:
        if original_label == 0:
            expected_range = "0-25"
            actual_indices = [idx for i, idx in enumerate(class_indices) if original_labels[i] == 0]
        else:
            expected_range = "26-29"
            actual_indices = [idx for i, idx in enumerate(class_indices) if original_labels[i] == 1]
        
        print(f"Original Label {original_label}:")
        print(f"  期望范围: {expected_range}")
        print(f"  实际范围: {min(actual_indices)}-{max(actual_indices)}")
        print(f"  样本数量: {len(actual_indices)}")
        print(f"  实际类别: {sorted(set(actual_indices))}")
        print()
    
    # 显示前10个样本的详细信息
    print("前10个样本详情:")
    for i in range(min(10, len(texts))):
        print(f"文本: {texts[i][:50]}...")
        print(f"  Original Label: {original_labels[i]}")
        print(f"  New Class Index: {class_indices[i]}")
        print(f"  类别名: {class_names[i]}")
        print(f"  置信度: {confidences[i]}")
        print()
    
    # 显示分类统计摘要
    print("分类统计摘要:")
    print("="*50)
    
    # 按original_label分组统计
    for original_label in [0, 1]:
        if original_label == 0:
            range_desc = "非交易相关 (0-25)"
        else:
            range_desc = "交易相关 (26-29)"
        
        indices_for_label = [idx for i, idx in enumerate(class_indices) if original_labels[i] == original_label]
        unique_indices = sorted(set(indices_for_label))
        
        print(f"Original Label {original_label} ({range_desc}):")
        print(f"  样本数量: {len(indices_for_label)}")
        print(f"  实际类别: {unique_indices}")
        print(f"  类别数量: {len(unique_indices)}")
        print()

    # 直接使用原始数据，不进行平衡
    print("\n数据使用策略:")
    print("直接使用原始数据，不进行数据平衡，保留所有信息")
    
    # 显示原始类别分布
    label_counts = Counter(labels)
    print(f"原始类别分布:")
    for label, count in sorted(label_counts.items()):
        print(f"  类别 {label}: {count} 条数据")
    
    # 检查类别分布，确保每个类别有足够的样本进行分层采样
    print("\n检查类别分布...")
    label_counts = Counter(labels)
    min_samples_per_class = min(label_counts.values())
    print(f"每个类别的最小样本数: {min_samples_per_class}")
    
    # 显示样本数量最少的几个类别
    sorted_counts = sorted(label_counts.items(), key=lambda x: x[1])
    print("样本数量最少的5个类别:")
    for label, count in sorted_counts[:5]:
        print(f"  类别 {label}: {count} 条数据")
    
    # 计算测试集大小
    test_size_samples = int(len(texts) * 0.2)
    print(f"测试集大小: {test_size_samples} 条数据")
    
    # 检查哪些类别样本不足
    insufficient_classes = [label for label, count in label_counts.items() if count < test_size_samples]
    if insufficient_classes:
        print(f"样本不足的类别: {insufficient_classes}")
        print("这些类别将无法进行分层采样")
    
    # 如果某些类别样本太少，使用随机采样
    if min_samples_per_class < 5:  # 如果某个类别少于5个样本
        print("某些类别样本数量太少，使用随机采样")
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )
    else:
        # 尝试分层采样，如果失败则回退到随机采样
        try:
            # 检查是否所有类别都有足够的样本
            test_size_samples = int(len(texts) * 0.2)
            can_stratify = all(count >= test_size_samples for count in label_counts.values())
            
            if can_stratify:
                train_texts, test_texts, train_labels, test_labels = train_test_split(
                    texts, labels, test_size=0.2, random_state=42, stratify=labels
                )
                print("使用分层采样成功")
            else:
                print("某些类别样本数量不足以支持分层采样，使用随机采样")
                train_texts, test_texts, train_labels, test_labels = train_test_split(
                    texts, labels, test_size=0.2, random_state=42
                )
        except Exception as e:
            print(f"分层采样失败，使用随机采样: {e}")
            train_texts, test_texts, train_labels, test_labels = train_test_split(
                texts, labels, test_size=0.2, random_state=42
            )
    
    print(f"\n数据划分:")
    print(f"  - 原始样本数: {len(texts)}")
    print(f"  - 训练集样本数: {len(train_texts)}")
    print(f"  - 测试集样本数: {len(test_texts)}")
    
    # 显示训练集和测试集的类别分布
    train_counts = Counter(train_labels)
    test_counts = Counter(test_labels)
    print(f"训练集类别分布:")
    for label, count in sorted(train_counts.items()):
        print(f"  类别 {label}: {count} 条数据")
    print(f"测试集类别分布:")
    for label, count in sorted(test_counts.items()):
        print(f"  类别 {label}: {count} 条数据")

    print(f"训练集大小: {len(train_texts)}")
    print(f"测试集大小: {len(test_texts)}")
    print(f"训练集类别分布: {convert_numpy_types(dict(Counter(train_labels)))}")
    print(f"测试集类别分布: {convert_numpy_types(dict(Counter(test_labels)))}")
    
    # 验证数据一致性
    print("\n验证数据一致性...")
    if len(train_texts) != len(train_labels):
        print(f"错误: 训练集文本数量({len(train_texts)})与标签数量({len(train_labels)})不匹配")
        raise ValueError("训练集数据不一致")
    
    if len(test_texts) != len(test_labels):
        print(f"错误: 测试集文本数量({len(test_texts)})与标签数量({len(test_labels)})不匹配")
        raise ValueError("测试集数据不一致")
    
    print("数据一致性验证通过")

    # 保持所有30个类别（0-29）
    all_classes = list(range(30))  # 0-29
    num_classes = 30
    print(f"\n保持所有30个类别: {all_classes}")
    print(f"类别数量: {num_classes}")
    
    # 创建类别映射（保持原始标签，但确保包含所有类别）
    class_mapping = {label: label for label in all_classes}
    print(f"类别映射: {class_mapping}")
    
    # 保持原始标签（已经是0-29范围内的值）
    mapped_labels = labels
    train_labels_mapped = train_labels
    test_labels_mapped = test_labels
    
    print(f"标签范围: {min(mapped_labels)} - {max(mapped_labels)}")
    
    # 初始化BERT多语言模型和tokenizer
    model_name = "bert-base-multilingual-cased"
    print(f"\n使用模型: {model_name}")
    print(f"分类数量: {num_classes}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 强制设置模型配置，确保使用30个类别
    from transformers import BertConfig
    config = BertConfig.from_pretrained(model_name)
    config.num_labels = num_classes  # 强制设置为30
    config.problem_type = "single_label_classification"
    config.id2label = {str(i): f"LABEL_{i}" for i in range(num_classes)}
    config.label2id = {f"LABEL_{i}": i for i in range(num_classes)}
    
    print(f"模型配置: num_labels={config.num_labels}")
    print(f"模型配置: id2label={config.id2label}")
    
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        config=config  # 使用自定义配置
    )

    # 数据预处理函数 - 添加数据增强
    def tokenize_function(examples):
        return tokenizer(
            examples["text"], 
            truncation=True, 
            padding=True, 
            max_length=512,
            return_tensors=None
        )
    
    # 使用默认的分类器，不进行复杂的修改
    # 保持模型的原始结构，确保稳定性

    # 创建数据集
    train_dataset = Dataset.from_dict({
        "text": train_texts,
        "labels": train_labels_mapped
    })

    test_dataset = Dataset.from_dict({
        "text": test_texts,
        "labels": test_labels_mapped
    })

    # 应用tokenization
    train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    test_dataset = test_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # 确保数据集有正确的字段名
    print(f"训练集字段: {train_dataset.column_names}")
    print(f"测试集字段: {test_dataset.column_names}")
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"测试集样本数: {len(test_dataset)}")

    print(f"训练集tokenized: {len(train_dataset)}")
    print(f"测试集tokenized: {len(test_dataset)}")
    print(f"训练集特征: {train_dataset[0].keys()}")

    # 数据收集器
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 创建输出目录
    os.makedirs("./classification_model", exist_ok=True)

    # 计算类别权重（使用频率反比法）
    print("\n=== 计算类别权重 ===")
    class_weights_dict = calculate_class_weights(train_labels_mapped, method='inverse_frequency')
    
    # 转换为tensor并移动到正确的设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = torch.FloatTensor([class_weights_dict.get(i, 1.0) for i in range(num_classes)]).to(device)
    print(f"类别权重tensor形状: {class_weights.shape}")
    print(f"类别权重tensor: {class_weights}")
    print(f"类别权重设备: {class_weights.device}")

    # 创建带权重的损失函数
    weighted_loss = WeightedCrossEntropyLoss(class_weights)

    # 定义评估指标 - 增加macro-F1分数
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        
        try:
            # 确保预测结果是正确的形状
            if len(predictions.shape) == 1:
                # 如果是一维数组，直接使用
                pred_labels = predictions
            else:
                # 如果是二维数组，取argmax
                pred_labels = np.argmax(predictions, axis=1)
            
            accuracy = (pred_labels == labels).mean()
            
            # 计算各种F1分数
            f1_macro = f1_score(labels, pred_labels, average='macro', zero_division=0)
            f1_weighted = f1_score(labels, pred_labels, average='weighted', zero_division=0)
            f1_micro = f1_score(labels, pred_labels, average='micro', zero_division=0)
            
            # 计算每个类别的F1分数
            f1_per_class = f1_score(labels, pred_labels, average=None, zero_division=0)
            
            return {
                "accuracy": accuracy,
                "f1_macro": f1_macro,
                "f1_weighted": f1_weighted,
                "f1_micro": f1_micro,
                "f1_per_class": f1_per_class.tolist()
            }
        except Exception as e:
            print(f"计算评估指标时出错: {e}")
            return {
                "accuracy": 0.0,
                "f1_macro": 0.0,
                "f1_weighted": 0.0,
                "f1_micro": 0.0,
                "f1_per_class": [0.0] * num_classes
            }

    # 第一阶段：冻结大部分层，只训练分类器
    print("\n=== 第一阶段：冻结BERT层，只训练分类器 ===")
    freeze_layers(model, num_layers_to_freeze=10)  # 冻结前10层
    
    # 第一阶段训练参数
    training_args_stage1 = TrainingArguments(
        output_dir="C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_B/classification_model",
        overwrite_output_dir=True,
        num_train_epochs=20,  # 第一阶段训练轮数
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        warmup_steps=100,
        learning_rate=1e-4,  # 相对较高的学习率
        weight_decay=0.01,
        logging_steps=50,
        save_steps=200,
        eval_steps=200,
        eval_strategy="steps",
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",  # 使用验证loss作为主要指标
        greater_is_better=False,  # loss越低越好
        fp16=torch.cuda.is_available(),
        dataloader_drop_last=True,
        report_to=None,
        lr_scheduler_type="cosine_with_restarts",
        warmup_ratio=0.1,
    )

    # 创建第一阶段Trainer
    trainer_stage1 = WeightedTrainer(
        model=model,
        args=training_args_stage1,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        weighted_loss=weighted_loss,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.001)]
    )

    print("开始第一阶段训练...")
    print(f"第一阶段训练参数:")
    print(f"  - 学习率: {training_args_stage1.learning_rate}")
    print(f"  - 训练轮数: {training_args_stage1.num_train_epochs}")
    print(f"  - 冻结层数: 10")
    print(f"  - 使用类别权重: 是")
    print(f"  - 主要评估指标: 验证loss (防止过拟合)")
    print(f"  - 权重衰减: {training_args_stage1.weight_decay}")
    print(f"  - 早停耐心值: 3")
    
    try:
        train_result_stage1 = trainer_stage1.train()
        print(f"第一阶段训练完成！训练结果: {train_result_stage1}")
    except Exception as e:
        print(f"第一阶段训练过程中出现错误: {e}")
        print("继续执行第二阶段...")

    # 第二阶段：解冻中间层
    print("\n=== 第二阶段：解冻中间层 ===")
    unfreeze_layers(model, num_layers_to_unfreeze=6)  # 解冻前6层
    
    # 第二阶段训练参数
    training_args_stage2 = TrainingArguments(
        output_dir="C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_B/classification_model",
        overwrite_output_dir=True,
        num_train_epochs=30,  # 第二阶段训练轮数
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        warmup_steps=150,
        learning_rate=5e-5,  # 降低学习率
        weight_decay=0.01,
        logging_steps=50,
        save_steps=200,
        eval_steps=200,
        eval_strategy="steps",
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",  # 使用验证loss作为主要指标
        greater_is_better=False,  # loss越低越好
        fp16=torch.cuda.is_available(),
        dataloader_drop_last=True,
        report_to=None,
        lr_scheduler_type="cosine_with_restarts",
        warmup_ratio=0.1,
    )

    # 创建第二阶段Trainer
    trainer_stage2 = WeightedTrainer(
        model=model,
        args=training_args_stage2,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        weighted_loss=weighted_loss,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.001)]
    )

    print("开始第二阶段训练...")
    print(f"第二阶段训练参数:")
    print(f"  - 学习率: {training_args_stage2.learning_rate}")
    print(f"  - 训练轮数: {training_args_stage2.num_train_epochs}")
    print(f"  - 解冻层数: 6")
    print(f"  - 使用类别权重: 是")
    print(f"  - 主要评估指标: 验证loss (防止过拟合)")
    print(f"  - 权重衰减: {training_args_stage2.weight_decay}")
    print(f"  - 早停耐心值: 3")
    
    try:
        train_result_stage2 = trainer_stage2.train()
        print(f"第二阶段训练完成！训练结果: {train_result_stage2}")
    except Exception as e:
        print(f"第二阶段训练过程中出现错误: {e}")
        print("继续执行第三阶段...")

    # 第三阶段：解冻所有层，使用很小的学习率
    print("\n=== 第三阶段：解冻所有层，微调 ===")
    # 解冻所有层，但保持embedding层冻结
    for param in model.parameters():
        param.requires_grad = True
    
    # 保持embedding层冻结，避免过度拟合
    if hasattr(model, 'bert') and hasattr(model.bert, 'embeddings'):
        for param in model.bert.embeddings.parameters():
            param.requires_grad = False
        print("保持embedding层冻结")
    
    print("已解冻除embedding外的所有层")
    
    # 第三阶段训练参数 - 非常保守的设置
    training_args_stage3 = TrainingArguments(
        output_dir="C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_B/classification_model",
        overwrite_output_dir=True,
        num_train_epochs=10,  # 大幅减少训练轮数
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        warmup_steps=50,  # 减少warmup
        learning_rate=1e-5,  # 使用极小的学习率
        weight_decay=0.1,  # 增加权重衰减
        logging_steps=50,
        save_steps=200,
        eval_steps=200,
        eval_strategy="steps",
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",  # 使用验证loss作为主要指标
        greater_is_better=False,  # loss越低越好
        fp16=torch.cuda.is_available(),
        dataloader_drop_last=True,
        report_to=None,
        lr_scheduler_type="cosine_with_restarts",
        warmup_ratio=0.1,
        # 添加正则化
        dataloader_pin_memory=False,
        remove_unused_columns=False,
    )

    # 创建第三阶段Trainer
    trainer_stage3 = WeightedTrainer(
        model=model,
        args=training_args_stage3,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        weighted_loss=weighted_loss,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.001)]
    )

    print("开始第三阶段训练...")
    print(f"第三阶段训练参数:")
    print(f"  - 学习率: {training_args_stage3.learning_rate}")
    print(f"  - 训练轮数: {training_args_stage3.num_train_epochs}")
    print(f"  - 解冻层数: 除embedding外的所有层")
    print(f"  - 使用类别权重: 是")
    print(f"  - 主要评估指标: 验证loss (防止过拟合)")
    print(f"  - 权重衰减: {training_args_stage3.weight_decay}")
    print(f"  - 早停耐心值: 2")
    
    try:
        train_result_stage3 = trainer_stage3.train()
        print(f"第三阶段训练完成！训练结果: {train_result_stage3}")
    except Exception as e:
        print(f"第三阶段训练过程中出现错误: {e}")

    # 验证模型是否正常工作
    print("\n验证模型...")
    try:
        # 测试一个简单的预测
        test_input = "测试文本"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        inputs = tokenizer(test_input, return_tensors="pt", truncation=True, padding=True, max_length=512)
        # 将输入移动到正确的设备
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            print(f"模型输出形状: {outputs.logits.shape}")
            print(f"模型输出类型: {type(outputs.logits)}")
        print("模型验证成功！")
    except Exception as e:
        print(f"模型验证失败: {e}")

    # 保存模型
    print("保存模型...")
    model.save_pretrained("C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_B/classification_model/final")
    tokenizer.save_pretrained("C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_B/classification_model/final")
    print("模型保存完成！")

    # 评估模型
    print("\n开始评估模型...")
    predictions = trainer_stage3.predict(test_dataset)
    
    # 检查预测结果的结构
    print(f"预测结果对象类型: {type(predictions)}")
    print(f"预测结果属性: {dir(predictions)}")
    
    # 安全地获取预测结果
    try:
        print(f"预测结果对象: {predictions}")
        print(f"预测结果类型: {type(predictions)}")
        
        # 检查predictions的属性
        if hasattr(predictions, 'predictions'):
            pred_array = predictions.predictions
            print(f"找到predictions属性: {pred_array}")
            if pred_array is None:
                print("predictions属性为None，尝试其他方法...")
                # 尝试手动进行预测
                pred_labels = []
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                
                for i in range(len(test_dataset)):
                    sample = test_dataset[i]
                    # 使用原始文本进行预测
                    original_text = test_texts[i]
                    inputs = tokenizer(
                        original_text,
                        return_tensors="pt",
                        truncation=True,
                        padding=True,
                        max_length=512
                    )
                    # 将输入移动到正确的设备
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                        pred = torch.argmax(outputs.logits, dim=1).item()
                        pred_labels.append(pred)
                pred_labels = np.array(pred_labels)
                print(f"手动预测完成，预测标签数量: {len(pred_labels)}")
                print(f"手动预测的类别分布: {dict(Counter(pred_labels))}")
            else:
                print(f"预测结果形状: {pred_array.shape}")
                print(f"预测结果类型: {type(pred_array)}")
                print(f"预测结果前5个值: {pred_array[:5]}")
                
                # 确保预测结果是正确的形状
                if len(pred_array.shape) == 1:
                    # 如果是一维数组，直接使用
                    pred_labels = pred_array
                    print("使用一维预测结果")
                else:
                    # 如果是二维数组，取argmax
                    pred_labels = np.argmax(pred_array, axis=1)
                    print("使用二维预测结果，取argmax")
        else:
            print("没有找到predictions属性，尝试其他属性...")
            if hasattr(predictions, 'logits'):
                pred_array = predictions.logits
            elif hasattr(predictions, 'outputs'):
                pred_array = predictions.outputs
            else:
                # 如果都没有，尝试手动预测
                print("尝试手动预测...")
                pred_labels = []
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                
                for i in range(len(test_dataset)):
                    sample = test_dataset[i]
                    inputs = tokenizer(
                        sample['text'] if 'text' in sample else "测试文本",
                        return_tensors="pt",
                        truncation=True,
                        padding=True,
                        max_length=512
                    )
                    # 将输入移动到正确的设备
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                        pred = torch.argmax(outputs.logits, dim=1).item()
                        pred_labels.append(pred)
                pred_labels = np.array(pred_labels)
                print(f"手动预测完成，预测标签数量: {len(pred_labels)}")
        
        # 获取真实标签
        if hasattr(predictions, 'label_ids'):
            true_labels = predictions.label_ids
        else:
            # 如果没有label_ids，从测试数据集获取
            true_labels = [sample['labels'] for sample in test_dataset]
            true_labels = np.array(true_labels)
        
        print(f"预测标签范围: {pred_labels.min()} - {pred_labels.max()}")
        print(f"真实标签范围: {true_labels.min()} - {true_labels.max()}")
        print(f"预测标签数量: {len(pred_labels)}")
        print(f"真实标签数量: {len(true_labels)}")
        
        # 显示详细的类别分布
        print(f"\n真实标签分布: {dict(Counter(true_labels))}")
        print(f"预测标签分布: {dict(Counter(pred_labels))}")
        
        # 检查缺失的类别
        true_classes = set(true_labels)
        pred_classes = set(pred_labels)
        missing_in_pred = true_classes - pred_classes
        extra_in_pred = pred_classes - true_classes
        
        if missing_in_pred:
            print(f"预测结果中缺失的类别: {sorted(missing_in_pred)}")
        if extra_in_pred:
            print(f"预测结果中多余的类别: {sorted(extra_in_pred)}")
        if not missing_in_pred and not extra_in_pred:
            print("预测结果的类别分布与真实标签一致")
            
    except Exception as e:
        print(f"处理预测结果时出错: {e}")
        print("使用手动预测方式...")
        # 手动进行预测
        pred_labels = []
        true_labels = []
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        for i in range(len(test_dataset)):
            sample = test_dataset[i]
            inputs = tokenizer(
                sample['text'] if 'text' in sample else "测试文本",
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            # 将输入移动到正确的设备
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                pred = torch.argmax(outputs.logits, dim=1).item()
                pred_labels.append(pred)
                true_labels.append(sample['labels'])
        
        pred_labels = np.array(pred_labels)
        true_labels = np.array(true_labels)
        print(f"手动预测完成，预测标签数量: {len(pred_labels)}")
        print(f"真实标签数量: {len(true_labels)}")

    print("\n分类报告:")
    # 创建30个类别的名称列表
    class_names = [f"类{i}" for i in range(30)]
    
    # 检查实际存在的类别
    actual_classes = sorted(set(true_labels))
    print(f"实际存在的类别: {actual_classes}")
    print(f"预测结果中的类别: {sorted(set(pred_labels))}")
    
    # 只对实际存在的类别生成报告
    if len(actual_classes) > 0:
        print(classification_report(true_labels, pred_labels, target_names=[f"类{i}" for i in actual_classes], labels=actual_classes, zero_division=0))
    else:
        print("没有找到实际类别，使用默认报告")
        print(classification_report(true_labels, pred_labels, zero_division=0))

    print("\n混淆矩阵:")
    if len(actual_classes) > 0:
        cm = confusion_matrix(true_labels, pred_labels, labels=actual_classes)
    else:
        cm = confusion_matrix(true_labels, pred_labels)
    print(cm)

    # 计算准确率和F1分数
    accuracy = (pred_labels == true_labels).mean()
    f1_macro = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    f1_weighted = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)
    f1_micro = f1_score(true_labels, pred_labels, average='micro', zero_division=0)
    
    print(f"\n=== 最终评估结果 ===")
    print(f"总体准确率: {accuracy:.4f}")
    print(f"Macro-F1分数: {f1_macro:.4f}")
    print(f"Weighted-F1分数: {f1_weighted:.4f}")
    print(f"Micro-F1分数: {f1_micro:.4f}")

    # 测试模型预测功能
    def predict_class(text):
        """预测单个文本的类别"""
        try:
            model.eval()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            
            # Tokenize输入
            inputs = tokenizer(
                text, 
                truncation=True, 
                padding=True, 
                max_length=512, 
                return_tensors="pt"
            )
            # 将输入移动到正确的设备
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # 预测
            with torch.no_grad():
                outputs = model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item()
            
            return predicted_class, confidence
        except Exception as e:
            print(f"预测时出错: {e}")
            return 0, 0.0

    # 测试一些例子
    test_examples = [
        # Rate Inquiry 测试
        "今日U換港咩價？",  # 中文问号
        "今日U換港咩價?",   # 英文问号
        "今日U換港咩價",    # 无标点
        
        # Trading Process 测试
        "你好，我想買USDT？",  # 中文问号
        "你好，我想買USDT?",   # 英文问号
        "你好，我想買USDT",    # 无标点
        
        # Branch Locations 测试
        "請問你地營業時間係幾點？",  # 中文问号
        "請問你地營業時間係幾點?",   # 英文问号
        "請問你地營業時間係幾點",    # 无标点
        
        # Make a Reservation 测试
        "我想預約今日下午3點。",  # 中文句号
        "我想預約今日下午3點.",   # 英文句号
        "我想預約今日下午3點",    # 无标点
        
        # USDT Cleanliness 测试
        "USDT係咪乾淨嘅？",  # 中文问号
        "USDT係咪乾淨嘅?",   # 英文问号
        "USDT係咪乾淨嘅",    # 无标点
        
        # 英文测试用例
        "What is the current USDT rate?",  # 英文问号
        "What is the current USDT rate",   # 无标点
        "When can I visit your store?",     # 英文问号
        "When can I visit your store",      # 无标点
        "How long does the transfer take?", # 英文问号
        "How long does the transfer take"   # 无标点
    ]

    print("\n测试预测功能:")
    print("="*60)
    for example in test_examples:
        predicted_class, confidence = predict_class(example)
        print(f"文本: {example}")
        print(f"预测类别: {predicted_class}")
        print(f"置信度: {confidence:.4f}")
        print("-"*60)

    # 保存训练结果和配置
    # 检查实际存在的类别
    actual_classes = sorted(set(true_labels))
    
    # 准备训练结果数据
    training_results = {
        "model_name": model_name,
        "total_samples": len(texts),
        "train_samples": len(train_texts),
        "test_samples": len(test_texts),
        "original_class_distribution": convert_numpy_types(dict(Counter(labels))),
        "mapped_class_distribution": convert_numpy_types(dict(Counter(mapped_labels))),
        "class_mapping": convert_numpy_types(class_mapping),
        "all_classes": convert_numpy_types(all_classes),
        "actual_classes_in_test": convert_numpy_types(actual_classes),
        "training_args_stage1": convert_numpy_types(training_args_stage1.to_dict()),
        "training_args_stage2": convert_numpy_types(training_args_stage2.to_dict()),
        "training_args_stage3": convert_numpy_types(training_args_stage3.to_dict()),
        "class_weights": convert_numpy_types(class_weights_dict),
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "f1_micro": float(f1_micro),
        "training_strategy": "three_stage_training_with_layer_unfreezing",
        "loss_function": "weighted_cross_entropy",
        "evaluation_metrics": ["accuracy", "f1_macro", "f1_weighted", "f1_micro"]
    }
    
    # 添加分类报告（如果存在）
    if len(actual_classes) > 0:
        try:
            classification_report_dict = classification_report(
                true_labels, pred_labels, 
                target_names=[f"类{i}" for i in actual_classes], 
                labels=actual_classes, 
                output_dict=True, 
                zero_division=0
            )
            training_results["classification_report"] = convert_numpy_types(classification_report_dict)
        except Exception as e:
            print(f"生成分类报告时出错: {e}")
            training_results["classification_report"] = {}
    else:
        training_results["classification_report"] = {}

    with open("./classification_model/training_results.json", "w", encoding="utf-8") as f:
        json.dump(training_results, f, ensure_ascii=False, indent=2)

    print("训练结果已保存到 ./classification_model/training_results.json")
    print("\n训练完成！")

    # 显示训练结果摘要
    print("\n=== 训练结果摘要 ===")
    print(f"模型: {model_name}")
    print(f"总样本数: {len(texts)}")
    print(f"训练样本数: {len(train_texts)}")
    print(f"测试样本数: {len(test_texts)}")
    print(f"类别分布: {convert_numpy_types(dict(Counter(labels)))}")
    print(f"总体准确率: {accuracy:.4f}")
    print(f"Macro-F1分数: {f1_macro:.4f}")
    print(f"Weighted-F1分数: {f1_weighted:.4f}")
    print(f"Micro-F1分数: {f1_micro:.4f}")
    print(f"模型保存路径: ./classification_model/final/")
    print(f"训练策略: 三阶段训练（逐层解冻）")
    print(f"损失函数: 带权重的交叉熵")
    print(f"评估指标: 准确率 + Macro-F1 + Weighted-F1 + Micro-F1")
    print("\n训练完成！模型已准备好用于预测。")

if __name__ == "__main__":
    main()