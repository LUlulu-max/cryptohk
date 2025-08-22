"""
数据增强工具函数
"""
import logging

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



