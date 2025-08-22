import json
import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from collections import Counter
import os
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def augment_text(text: str) -> list:
    """
    对文本进行数据增强，创建不同标点版本
    
    策略：
    1. 保留原始文本
    2. 如果有标点，添加无标点版本
    3. 如果无标点，添加多个标点版本
    4. 对问句特殊处理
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

def load_and_augment_data(file_path: str) -> tuple:
    """加载数据并进行增强"""
    texts = []
    labels = []
    augmented_texts = []
    augmented_labels = []
    
    logger.info(f"Loading data from {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # 获取标签
                if 'classification' in data:
                    label = int(data['classification'])
                elif 'label' in data:
                    label = int(data['label'])
                else:
                    logger.warning(f"Line {line_num}: Missing label field")
                    continue
                
                # 验证标签范围
                if not (0 <= label <= 3):
                    logger.warning(f"Line {line_num}: Invalid label {label}")
                    continue
                
                # 保存原始数据
                texts.append(data['text'])
                labels.append(label)
                
                # 数据增强
                augmented = augment_text(data['text'])
                augmented_texts.extend(augmented)
                augmented_labels.extend([label] * len(augmented))
                
            except Exception as e:
                logger.error(f"Error processing line {line_num}: {e}")
                continue
    
    logger.info(f"Original dataset size: {len(texts)}")
    logger.info(f"Augmented dataset size: {len(augmented_texts)}")
    
    return augmented_texts, augmented_labels

def compute_metrics(pred):
    """计算评估指标"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    
    # 计算每个类别的指标
    class_report = classification_report(labels, preds, output_dict=True)
    
    metrics = {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }
    
    # 添加每个类别的F1分数
    for i in range(4):
        metrics[f'f1_class_{i}'] = class_report[str(i)]['f1-score']
    
    return metrics

def main():
    # 数据路径
    data_path = "C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_A/data/classified_message.jsonl"
    
    # 加载并增强数据
    texts, labels = load_and_augment_data(data_path)
    
    # 显示类别分布
    label_counts = Counter(labels)
    logger.info("\n类别分布:")
    for label, count in sorted(label_counts.items()):
        logger.info(f"类别 {label}: {count} 条数据")
    
    # 数据分割
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    logger.info(f"\n数据集大小:")
    logger.info(f"训练集: {len(train_texts)} 样本")
    logger.info(f"测试集: {len(test_texts)} 样本")
    
    # 初始化tokenizer和模型
    model_name = "bert-base-multilingual-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # 创建模型
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=4,
        id2label={0: "general_inquiry", 1: "trading_service", 
                 2: "unrelated_questions", 3: "basic_crypto_knowledge"},
        label2id={"general_inquiry": 0, "trading_service": 1,
                 "unrelated_questions": 2, "basic_crypto_knowledge": 3}
    )
    
    # 数据预处理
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
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir="C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_A/classification_model",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=10,  # 增加训练轮数
        weight_decay=0.01,
        evaluation_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=3,
        logging_dir="./logs",
        logging_steps=50,
        gradient_accumulation_steps=2,
        fp16=True,  # 使用混合精度训练
        warmup_ratio=0.1,
        dataloader_num_workers=4,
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
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    # 开始训练
    logger.info("Starting training...")
    trainer.train()
    
    # 评估模型
    logger.info("Evaluating model...")
    results = trainer.evaluate()
    logger.info(f"Evaluation results: {results}")
    
    # 保存最终模型
    output_dir = "C:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/bert_finetuned_A/classification_model/final"
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 在测试集上进行预测
    predictions = trainer.predict(test_dataset)
    pred_labels = predictions.predictions.argmax(-1)
    
    # 打印详细的分类报告
    logger.info("\nDetailed Classification Report:")
    logger.info(classification_report(test_labels, pred_labels, 
                                   target_names=["general_inquiry", "trading_service", 
                                               "unrelated_questions", "basic_crypto_knowledge"]))
    
    # 保存一些测试样例的预测结果
    test_examples = [
        "where are you located",  # 无标点
        "where are you located?",  # 英文问号
        "where are you located？",  # 中文问号
        "what is bitcoin",        # 无标点
        "what is bitcoin?",       # 英文问号
        "what is bitcoin？"       # 中文问号
    ]
    
    logger.info("\nTesting with example queries:")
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
            
        logger.info(f"\nInput: {example}")
        logger.info(f"Predicted class: {model.config.id2label[pred_class]}")
        logger.info(f"Confidence: {confidence:.4f}")
    
    logger.info("\nTraining completed successfully!")

if __name__ == "__main__":
    main()



