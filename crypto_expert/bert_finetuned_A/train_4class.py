import json
import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from collections import Counter
import os

def augment_text(text: str) -> list:
    """
    对文本进行数据增强，创建不同标点版本
    """
    augmented = []
    # 清理文本，标准化空白字符
    text = ' '.join(text.strip().split())
    augmented.append(text)  # 添加原始文本
    
    # 清理文本，去除末尾标点
    cleaned_text = text.rstrip('?？!！.。')
    
    # 检查是否是问句（以疑问词开头）
    question_words = ['what', 'where', 'when', 'why', 'how', 'which', 'who',
                     '什么', '哪里', '为什么', '怎么', '如何', '多少', '谁', '哪个']
    is_question = any(cleaned_text.lower().startswith(word) for word in question_words)
    
    if cleaned_text != text:  # 原文有标点
        augmented.append(cleaned_text)  # 添加无标点版本
    else:  # 原文无标点
        if is_question:
            augmented.append(cleaned_text + '?')  # 英文问号
            augmented.append(cleaned_text + '？')  # 中文问号
        else:
            augmented.append(cleaned_text + '。')  # 中文句号
            augmented.append(cleaned_text + '.')   # 英文句号
    
    return list(set(augmented))  # 去重

def load_data(file_path):
    """加载数据并进行增强"""
    texts = []
    labels = []
    augmented_texts = []
    augmented_labels = []
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    data_point = json.loads(line)
                    
                    # 检查字段名，支持"classification"和"label"
                    if 'classification' in data_point:
                        label = int(data_point['classification'])
                    elif 'label' in data_point:
                        label = int(data_point['label'])
                    else:
                        print(f"Warning: Line {line_num} missing both 'classification' and 'label' fields, skipping")
                        continue
                    
                    # 确保标签在0-3范围内
                    if label < 0 or label > 3:
                        print(f"Warning: Label {label} at line {line_num} is out of range [0-3], skipping")
                        continue
                    
                    # 数据增强
                    original_text = data_point['text']
                    augmented = augment_text(original_text)
                    augmented_texts.extend(augmented)
                    augmented_labels.extend([label] * len(augmented))
                    
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    print(f"Skipping line {line_num} due to error: {e}")
                    continue
    
    print(f"Original dataset size: {len(texts)}")
    print(f"Augmented dataset size: {len(augmented_texts)}")
    return augmented_texts, augmented_labels

def convert_numpy_types(obj):
    """转换numpy类型为Python原生类型,用于JSON序列化"""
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

def compute_metrics(pred):
    """计算评估指标"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    # 数据路径
    data_path = "C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_A/data/classified_message.jsonl"
    
    print("Loading data...")
    texts, labels = load_data(data_path)
    
    # 验证数据一致性
    if len(texts) != len(labels):
        print(f"错误: 文本数量({len(texts)})与标签数量({len(labels)})不匹配")
        print("这可能是由于数据加载过程中的过滤导致的")
        raise ValueError("数据加载后数组长度不一致")
    
    print(f"Loaded {len(texts)} samples successfully")
    print(f"Label distribution: {np.bincount(labels)}")
    
    # 检查是否所有4个类别都有数据
    unique_labels = sorted(set(labels))
    if len(unique_labels) != 4:
        print(f"Warning: Expected 4 classes but found {len(unique_labels)} classes: {unique_labels}")
    
    # 显示详细的类别分布
    print("\n详细类别分布:")
    label_counts = Counter(labels)
    for label in sorted(label_counts.keys()):
        count = label_counts[label]
        print(f"  类别 {label}: {count} 条数据")
    
    # 检查类别分布，确保每个类别有足够的样本进行分层采样
    print("\n检查类别分布...")
    min_samples_per_class = min(label_counts.values())
    print(f"每个类别的最小样本数: {min_samples_per_class}")
    
    # 显示样本数量最少的几个类别
    sorted_counts = sorted(label_counts.items(), key=lambda x: x[1])
    print("样本数量最少的类别:")
    for label, count in sorted_counts:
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
    print(f"训练集: {len(train_texts)} 条数据")
    print(f"测试集: {len(test_texts)} 条数据")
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

    # 初始化tokenizer和模型
    model_name = "bert-base-multilingual-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 创建4分类模型
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=4,
        id2label={0: "class_0", 1: "class_1", 2: "class_2", 3: "class_3"},
        label2id={"class_0": 0, "class_1": 1, "class_2": 2, "class_3": 3}
    )
    
    print(f"Model configuration:")
    print(f"Number of labels: {model.num_labels}")
    print(f"Label mapping: {model.config.label2id}")
    
    # 数据预处理函数
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding=False,
            max_length=512,
            return_tensors=None
        )
    
    # 创建数据集
    train_dataset = Dataset.from_dict({
        "text": train_texts,
        "labels": train_labels
    })
    
    test_dataset = Dataset.from_dict({
        "text": test_texts,
        "labels": test_labels
    })
    
    # 应用tokenization
    train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    test_dataset = test_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # 数据整理器
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # 训练参数 - 针对增强数据集优化
    training_args = TrainingArguments(
        output_dir="C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_A/classification_model",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,  # 增加训练轮数
        weight_decay=0.01,
        eval_strategy="steps",  # 更频繁的评估
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        push_to_hub=False,
        logging_dir="./logs",
        logging_steps=50,
        save_total_limit=3,
        metric_for_best_model="f1",
        greater_is_better=True,
        warmup_ratio=0.1,  # 使用比例而不是步数
        dataloader_num_workers=4,
        gradient_accumulation_steps=2,  # 添加梯度累积
        fp16=True,  # 使用混合精度训练
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # 开始训练
    print("Starting training...")
    trainer.train()
    
    # 评估模型
    print("Evaluating model...")
    results = trainer.evaluate()
    print(f"Final evaluation results: {results}")
    
    # 保存最终模型
    trainer.save_model("C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_A/classification_model/final")
    tokenizer.save_pretrained("C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_A/classification_model/final")

    # 在测试集上进行预测
    predictions = trainer.predict(test_dataset)
    pred_labels = predictions.predictions.argmax(-1)
    
    # 打印详细的分类报告
    print("\nDetailed Classification Report:")
    print(classification_report(test_labels, pred_labels, 
                              target_names=["general_inquiry", "trading_service", 
                                          "unrelated_questions", "basic_crypto_knowledge"]))
    
    # 测试有无标点的样例
    test_examples = [
        "where are you located",  # 无标点
        "where are you located?",  # 英文问号
        "where are you located？",  # 中文问号
        "what is bitcoin",        # 无标点
        "what is bitcoin?",       # 英文问号
        "what is bitcoin？",      # 中文问号
        "今日U換港咩價",         # 无标点
        "今日U換港咩價？",       # 中文问号
        "今日U換港咩價?"         # 英文问号
    ]
    
    print("\nTesting with example queries:")
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    for example in test_examples:
        inputs = tokenizer(example, return_tensors="pt", truncation=True, padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred_class].item()
            
        print(f"\nInput: {example}")
        print(f"Predicted class: {model.config.id2label[pred_class]}")
        print(f"Confidence: {confidence:.4f}")
    
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    main()