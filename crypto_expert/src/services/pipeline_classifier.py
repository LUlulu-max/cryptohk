import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Tuple, Dict, Any
import os
import logging as logging
from dotenv import load_dotenv
from langdetect import detect
from zhconv import convert
import unicodedata
import codecs

# Load environment variables
load_dotenv("config/.env")

# Set up basic logging with UTF-8 encoding support
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(stream=open('logs/pipeline.log', 'a', encoding='utf-8')) if os.path.exists('logs') else logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class LanguageResponseHandler:
    """处理多语言响应的工具类"""
    
    # 语言代码映射
    LANGUAGE_MAPPING = {
        'zh-hans': 'simplified_chinese',
        'zh-hant': 'traditional_chinese', 
        'en': 'english'
    }
    
    # 标准回复模板
    RESPONSE_TEMPLATES = {
        'simplified_chinese': {
            'thank_you': '谢谢您的问题！如果您还有其他疑问，请随时询问。',
            'error': '抱歉，系统遇到了一些问题。请稍后再试或联系客服。',
            'no_response': '抱歉，我无法回答这个问题。',
            'classification_error': '抱歉，无法理解您的问题。请重新表述。'
        },
        'traditional_chinese': {
            'thank_you': '謝謝您的問題！如果您還有其他疑問，請隨時詢問。',
            'error': '抱歉，系統遇到了一些問題。請稍後再試或聯繫客服。',
            'no_response': '抱歉，我無法回答這個問題。',
            'classification_error': '抱歉，我無法理解您的問題。請重新表述。'
        },
        'english': {
            'thank_you': 'Thank you for your question! If you have any other inquiries, please feel free to ask.',
            'error': 'Sorry, the system encountered some issues. Please try again later or contact customer service.',
            'no_response': 'Sorry, I cannot answer this question.',
            'classification_error': 'Sorry, I cannot understand your question. Please rephrase it.'
        }
    }
    
    @classmethod
    def get_response_language_code(cls, classification_result: Dict[str, Any]) -> str:
        """
        从分类结果中获取回复语言代码
        
        Args:
            classification_result: 分类结果字典
            
        Returns:
            语言代码 ('simplified_chinese' 或 'traditional_chinese' 或 'english')
        """
        response_lang = classification_result.get('response_language', 'en')
        return cls.LANGUAGE_MAPPING.get(response_lang, 'english')
    
    @classmethod
    def get_template_response(cls, classification_result: Dict[str, Any], template_type: str) -> str:
        """
        获取模板化回复
        
        Args:
            classification_result: 分类结果字典
            template_type: 模板类型 ('thank_you', 'error', 'no_response', 'classification_error')
            
        Returns:
            对应语言的模板回复
        """
        lang_code = cls.get_response_language_code(classification_result)
        return cls.RESPONSE_TEMPLATES.get(lang_code, {}).get(template_type, 
                                                           cls.RESPONSE_TEMPLATES['english'][template_type])
    
    @classmethod
    def should_use_chinese_response(cls, classification_result: Dict[str, Any]) -> bool:
        """
        判断是否应该使用中文回复
        
        Args:
            classification_result: 分类结果字典
            
        Returns:
            是否使用中文回复
        """
        lang_code = cls.get_response_language_code(classification_result)
        return lang_code in ['simplified_chinese', 'traditional_chinese']
    
    @classmethod
    def get_language_instruction_for_rag(cls, classification_result: Dict[str, Any]) -> str:
        """
        获取RAG系统的语言指令
        
        Args:
            classification_result: 分类结果字典
            
        Returns:
            RAG系统语言指令
        """
        if cls.should_use_chinese_response(classification_result):
            variant = classification_result.get('response_language', 'zh-hant')  # 香港项目默认繁体
            if variant == 'zh-hant':
                return "请用繁体中文回复。"
            else:
                return "请用简体中文回复。"
        else:
            return "Please respond in English."
    
    @classmethod
    def get_language_instruction_for_llm(cls, classification_result: Dict[str, Any]) -> str:
        """
        获取LLM的详细语言指令
        
        Args:
            classification_result: 分类结果字典
            
        Returns:
            LLM语言指令
        """
        if cls.should_use_chinese_response(classification_result):
            variant = classification_result.get('response_language', 'zh-hant')  # 香港项目默认繁体
            if variant == 'zh-hant':
                return "請使用繁體中文回答問題，語言風格要正式且專業。"
            else:
                return "请使用简体中文回答问题，语言风格要正式且专业。"
        else:
            return "Please respond in English with a formal and professional tone."


class EncodingHandler:
    """专门处理编码相关问题的工具类"""
    
    @staticmethod   
    def ensure_utf8(text: str) -> str:
        """
        确保文本是正确的UTF-8编码
        
        Args:
            text: 输入文本
            
        Returns:
            正确编码的UTF-8文本
        """
        if not isinstance(text, str):
            return str(text)
        
        try:
            # 1. 首先尝试检测是否已经是正确的UTF-8
            text.encode('utf-8').decode('utf-8')
            # 如果没有异常，说明文本已经是正确的UTF-8，直接返回
            return text
        except UnicodeError:
            logger.warning(f"Text encoding issue detected, attempting to fix")
        
        # 2. 只有在确实存在编码问题时才尝试修复
        encoding_attempts = [
            'utf-8',
            'gbk',
            'gb2312', 
            'big5',
            'latin1',
            'cp1252',
            'iso-8859-1'
        ]
        
        for encoding in encoding_attempts:
            try:
                if isinstance(text, bytes):
                    # 如果是字节，尝试解码
                    decoded_text = text.decode(encoding)
                else:
                    # 如果是字符串，尝试重新编码解码
                    decoded_text = text.encode('latin1').decode(encoding)
                
                # 验证解码结果是否合理
                decoded_text.encode('utf-8')
                logger.info(f"Successfully fixed encoding using {encoding}")
                return decoded_text
                
            except (UnicodeError, LookupError):
                continue
        
        # 3. 如果所有方法都失败，返回原文（不使用replace模式以避免问号替换）
        logger.error("Failed to fix encoding, returning original text")
        return text
    
    @staticmethod
    def detect_encoding_corruption(text: str) -> Dict[str, Any]:
        """
        检测文本是否存在编码损坏
        
        Args:
            text: 输入文本
            
        Returns:
            检测结果字典
        """
        result = {
            "is_corrupted": False,
            "corruption_type": None,
            "confidence": 0.0,
            "details": {}
        }
        
        if not text:
            return result
        
        # 检测问号损坏（如"???????"）
        question_mark_ratio = text.count('?') / len(text) if len(text) > 0 else 0
        if question_mark_ratio > 0.7 and len(text) < 30:
            result["is_corrupted"] = True
            result["corruption_type"] = "question_mark_replacement"
            result["confidence"] = question_mark_ratio
            result["details"]["question_marks"] = text.count('?')
        
        # 检测替换字符损坏（如"���"）
        replacement_char_count = text.count('�')
        if replacement_char_count > 0:
            result["is_corrupted"] = True
            result["corruption_type"] = "replacement_character"
            result["confidence"] = replacement_char_count / len(text)
            result["details"]["replacement_chars"] = replacement_char_count
        
        # 检测字符代码异常
        suspicious_chars = 0
        for char in text:
            code = ord(char)
            # 检测可疑的控制字符或异常Unicode范围
            if (code < 32 and code not in [9, 10, 13]) or (0xFFF0 <= code <= 0xFFFF):
                suspicious_chars += 1
        
        if suspicious_chars > 0:
            suspicion_ratio = suspicious_chars / len(text)
            if suspicion_ratio > 0.1:  # 如果超过10%的字符可疑
                result["is_corrupted"] = True
                result["corruption_type"] = "suspicious_characters"
                result["confidence"] = max(result["confidence"], suspicion_ratio)
                result["details"]["suspicious_chars"] = suspicious_chars
        
        return result
    
    @staticmethod
    def normalize_unicode(text: str, form: str = 'NFC') -> str:
        """
        Unicode标准化
        
        Args:
            text: 输入文本
            form: 标准化形式 ('NFC', 'NFD', 'NFKC', 'NFKD')
            
        Returns:
            标准化后的文本
        """
        try:
            return unicodedata.normalize(form, text)
        except Exception as e:
            logger.warning(f"Unicode normalization failed: {e}")
            return text
    
    @staticmethod
    def safe_log_text(text: str, max_chars: int = 50) -> str:
        """
        安全地记录文本到日志（避免编码问题）
        
        Args:
            text: 要记录的文本
            max_chars: 最大字符数
            
        Returns:
            安全的日志文本
        """
        try:
            if not text:
                return "(empty)"
            
            # 截断文本
            display_text = text[:max_chars]
            if len(text) > max_chars:
                display_text += "..."
            
            # 尝试编码测试
            display_text.encode('utf-8')
            return display_text
            
        except UnicodeError:
            # 如果编码有问题，返回字符代码表示
            char_codes = [ord(c) for c in text[:10]]
            return f"[ENCODING_ISSUE: chars={char_codes}]"
        except Exception as e:
            return f"[LOG_ERROR: {str(e)}]"


class LanguageDetector:
    """改进的语言检测和处理组件"""
    
    # 繁体中文特有字符集
    TRADITIONAL_CHINESE_CHARS = set([
        '們', '個', '會', '時', '來', '對', '現', '說', '這', '還', '過', '沒', '開', '關',
        '見', '長', '點', '動', '經', '學', '問', '當', '應', '發', '話', '聲', '頭', '電',
        '車', '門', '間', '書', '樣', '進', '師', '錢', '數', '調', '機', '實', '認', '種',
        '變', '體', '處', '張', '達', '陣', '務', '連', '運', '標', '準', '區', '報', '統',
        '傳', '導', '結', '極', '據', '層', '級', '線', '態', '環', '營', '輕', '確', '劃',
        '廣', '優', '選', '專', '項', '團', '計', '議', '類', '題', '產', '業', '設', '備',
        '網', '際', '術', '術', '價', '質', '險', '險', '維', '護', '負', '責', '約', '費',
        # 香港粤语特有字符
        '係', '嘅', '咗', '喺', '佢', '咁', '啲', '嗰', '咩', '咪', '咋', '啫', '嘢', '冇',
        '乜', '嚟', '攞', '搵', '諗', '睇', '聽', '講', '話', '同', '俾', '畀', '咪', '唔',
        '嘛', '咋', '啦', '囉', '㗎', '喇', '囖', '嘞', '咯', '嗱', '噃', '啵', '啰', '哩'
    ])
    
    # 简体中文特有字符集
    SIMPLIFIED_CHINESE_CHARS = set([
        '们', '个', '会', '时', '来', '对', '现', '说', '这', '还', '过', '没', '开', '关',
        '见', '长', '点', '动', '经', '学', '问', '当', '应', '发', '话', '声', '头', '电',
        '车', '门', '间', '书', '样', '进', '师', '钱', '数', '调', '机', '实', '认', '种',
        '变', '体', '处', '张', '达', '阵', '务', '连', '运', '标', '准', '区', '报', '统',
        '传', '导', '结', '极', '据', '层', '级', '线', '态', '环', '营', '轻', '确', '划',
        '广', '优', '选', '专', '项', '团', '计', '议', '类', '题', '产', '业', '设', '备',
        '网', '际', '术', '术', '价', '质', '险', '险', '维', '护', '负', '责', '约', '费'
    ])
    
    # 英文常用词汇
    ENGLISH_WORDS = set([
        'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for', 'not',
        'on', 'with', 'he', 'as', 'you', 'do', 'at', 'this', 'but', 'his', 'by', 'from',
        'they', 'she', 'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their',
        'what', 'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which', 'go', 'me', 'when',
        'make', 'can', 'like', 'time', 'no', 'just', 'him', 'know', 'take', 'people', 'into',
        'year', 'your', 'good', 'some', 'could', 'them', 'see', 'other', 'than', 'then',
        'now', 'look', 'only', 'come', 'its', 'over', 'think', 'also', 'back', 'after',
        'use', 'two', 'how', 'our', 'work', 'first', 'well', 'way', 'even', 'new', 'want',
        'because', 'any', 'these', 'give', 'day', 'most', 'us', 'is', 'was', 'are', 'been',
        'has', 'had', 'were', 'said', 'each', 'may', 'before', 'right', 'through', 'much',
        'where', 'should', 'own', 'while', 'mean', 'find', 'help', 'turn', 'tell', 'small'
    ])
    
    # 数字和标点符号
    NUMBERS_PUNCTUATION = set('0123456789.,!?;:()[]{}"\'-/@#$%^&*+=<>|\\`~_')
    
    @staticmethod
    def normalize_text_for_bert(text: str, language_variant: str = 'en') -> str:
        """
        为BERT模型标准化文本格式和标点符号
        
        Args:
            text: 输入文本
            language_variant: 语言变体 ('en', 'zh-hans', 'zh-hant')
            
        Returns:
            标准化后的文本
        """
        if not text:
            return text
            
        # 确保UTF-8编码安全
        text = EncodingHandler.ensure_utf8(text)
        
        # 去除多余空白字符
        text = ' '.join(text.split())
        
        # 根据语言类型进行不同的标点符号处理
        if language_variant.startswith('zh'):
            # 中文文本标准化
            text = LanguageDetector._normalize_chinese_punctuation(text)
        else:
            # 英文文本标准化
            text = LanguageDetector._normalize_english_punctuation(text)
        
        # 通用标准化
        text = LanguageDetector._normalize_common_patterns(text)
        
        return text.strip()
    
    @staticmethod
    def _normalize_chinese_punctuation(text: str) -> str:
        """标准化中文标点符号"""
        import re
        
        # 中文标点符号映射 - 暂时移除引号映射避免语法问题
        punctuation_map = {
            '，': '，',  # 全角逗号
            '。': '。',  # 全角句号
            '？': '？',  # 全角问号
            '！': '！',  # 全角感叹号
            '：': '：',  # 全角冒号
            '；': '；',  # 全角分号
            '（': '（', # 全角左括号
            '）': '）', # 全角右括号
            '【': '【', # 全角左方括号
            '】': '】', # 全角右方括号
        }
        
        # 将半角标点转换为全角标点
        half_to_full_map = {
            ',': '，',
            '.': '。',
            '?': '？',
            '!': '！',
            ':': '：',
            ';': '；',
            '(': '（',
            ')': '）',
            '[': '【',
            ']': '】',
        }
        
        # 应用转换
        for half, full in half_to_full_map.items():
            text = text.replace(half, full)
        
        # 处理没有标点符号的问题：如果是疑问词开头且没有问号，添加问号
        question_patterns = [
            r'^(什么|什麼|怎么|怎麼|为什么|為什麼|哪里|哪裡|哪个|哪個|多少|几|幾|何时|何時|如何)',
            r'^(what|how|why|where|which|when|who)',
        ]
        
        for pattern in question_patterns:
            if re.search(pattern, text, re.IGNORECASE) and not re.search(r'[？?]', text):
                text += '？'
                break
        
        # 处理陈述句：如果没有任何结束标点，添加句号
        if not re.search(r'[。！？，；：]$', text):
            text += '。'
        
        return text
    
    @staticmethod
    def _normalize_english_punctuation(text: str) -> str:
        """标准化英文标点符号"""
        import re
        
        # 处理没有标点符号的问题：如果是疑问词开头且没有问号，添加问号
        question_patterns = [
            r'^(what|how|why|where|which|when|who|is|are|can|could|would|will|do|does|did)',
        ]
        
        for pattern in question_patterns:
            if re.search(pattern, text, re.IGNORECASE) and not re.search(r'[?!.]', text):
                text += '?'
                break
        
        # 处理陈述句：如果没有任何结束标点，添加句号
        if not re.search(r'[.!?]$', text):
            text += '.'
        
        return text
    
    @staticmethod
    def _normalize_common_patterns(text: str) -> str:
        """标准化通用模式"""
        import re
        
        # 移除多余的空格
        text = re.sub(r'\s+', ' ', text)
        
        # 标准化连续的标点符号
        text = re.sub(r'[？?]{2,}', '？', text)  # 多个问号
        text = re.sub(r'[！!]{2,}', '！', text)  # 多个感叹号
        text = re.sub(r'[。.]{2,}', '。', text)  # 多个句号
        text = re.sub(r'[，,]{2,}', '，', text)  # 多个逗号
        
        # 移除首尾的标点符号（除了问号和感叹号）
        text = re.sub(r'^[，,；;：:]', '', text)
        
        return text
    
    @staticmethod
    def detect_language(text: str) -> Dict[str, str]:
        """
        简化但精准的语言检测方法
        
        逻辑：
        1. 如果包含中文字符，根据简繁体特征判断 zh-hans 或 zh-hant
        2. 如果全是英文，返回 en
        3. 中英混合时，以中文部分的简繁体特征为准
        4. 对文本进行标点符号标准化，提高BERT模型识别准确性
        
        Returns:
            Dict包含:
            - language_code: 'en', 'zh'
            - variant: 'en', 'zh-hans', 'zh-hant'
            - original_text: 原始文本
            - normalized_text: 标点符号标准化后的文本
            - confidence: 检测置信度
            - mixed_language: 是否为混合语言
        """
        try:
            # Step 0: 确保UTF-8编码
            original_text = text
            text = EncodingHandler.ensure_utf8(text)
            text = text.strip()
            
            if not text:
                return {
                    "language_code": "en",
                    "variant": "en",
                    "original_text": original_text,
                    "normalized_text": text,
                    "confidence": 1.0,
                    "mixed_language": False
                }
            
            # 统计字符类型
            chinese_chars = 0
            english_chars = 0
            traditional_score = 0
            simplified_score = 0
            cantonese_score = 0
            total_chars = 0
            
            # 分析每个字符
            for char in text:
                # 跳过数字和标点
                if char in '0123456789.,!?;:()[]{}"\'-/@#$%^&*+=<>|\\`~_ \t\n':
                    continue
                
                total_chars += 1
                
                # 检查是否为中文字符
                if '\u4e00' <= char <= '\u9fff':
                    chinese_chars += 1
                    
                    # 繁体中文特征检测（更精确的特征字符）
                    if char in LanguageDetector.TRADITIONAL_CHINESE_CHARS:
                        traditional_score += 2  # 繁体特征字符给高分
                        
                        # 粤语特有字符给额外分数
                        if char in ['係', '嘅', '咗', '喺', '佢', '咁', '啲', '嗰', '咩', '咪', '咋', '啫', '嘢', '冇',
                                  '乜', '嚟', '攞', '搵', '諗', '睇', '聽', '講', '俾', '畀', '唔', '啦', '囉', '㗎', '喇']:
                            cantonese_score += 3  # 粤语特征给最高分
                    
                    # 简体中文特征检测
                    if char in LanguageDetector.SIMPLIFIED_CHINESE_CHARS:
                        simplified_score += 2  # 简体特征字符给高分
                
                elif char.isalpha():
                    english_chars += 1
            
            # 如果没有有意义的字符，默认为英文
            if total_chars == 0:
                return {
                    "language_code": "en",
                    "variant": "en",
                    "original_text": original_text,
                    "normalized_text": LanguageDetector.normalize_text_for_bert(text, 'en'),
                    "confidence": 0.5,
                    "mixed_language": False
                }
            
            # 判断是否包含中文
            has_chinese = chinese_chars > 0
            has_english = english_chars > 0
            mixed_language = has_chinese and has_english
            
            if has_chinese:
                # 包含中文字符，判断简繁体
                # 考虑粤语特征（粤语通常使用繁体字形）
                total_traditional_score = traditional_score + cantonese_score
                
                if total_traditional_score > simplified_score:
                    # 繁体中文/粤语
                    variant = 'zh-hant'
                    language_code = 'zh'
                    
                    # 计算置信度
                    if cantonese_score > 0:
                        confidence = min(0.95, 0.7 + (cantonese_score / chinese_chars))
                    else:
                        confidence = min(0.9, 0.6 + (traditional_score / chinese_chars))
                        
                elif simplified_score > 0:
                    # 简体中文
                    variant = 'zh-hans'
                    language_code = 'zh'
                    confidence = min(0.9, 0.6 + (simplified_score / chinese_chars))
                    
                else:
                    # 没有明显的简繁体特征，使用 langdetect 或默认判断
                    try:
                        # 先尝试用 zhconv 转换测试
                        hant_text = convert(text, 'zh-hant')
                        hans_text = convert(text, 'zh-hans')
                        
                        # 如果转换后和原文相同，说明原文就是那种字体
                        if text == hant_text and text != hans_text:
                            variant = 'zh-hant'
                        elif text == hans_text and text != hant_text:
                            variant = 'zh-hans'
                        else:
                            # 使用 langdetect 作为备选
                            try:
                                lang = detect(text)
                                if lang == 'zh':
                                    # 默认判断：如果包含更多现代用词，可能是简体
                                    # 但保守起见，根据地理位置（香港项目）默认为繁体
                                    variant = 'zh-hant'
                                else:
                                    variant = 'zh-hans'  # 安全默认
                            except:
                                # 检测失败，根据项目特点默认为繁体（香港项目）
                                variant = 'zh-hant'
                        
                        language_code = 'zh'
                        confidence = 0.7
                        
                    except:
                        # 转换失败，默认为繁体
                        variant = 'zh-hant'
                        language_code = 'zh'
                        confidence = 0.6
                
                # 对文本进行标点符号标准化，提高BERT模型识别准确性
                normalized_text = LanguageDetector.normalize_text_for_bert(text, variant)
                try:
                    logger.info(f"Text normalized for BERT: original='{text}' -> normalized='{normalized_text}'")
                except UnicodeEncodeError:
                    logger.info(f"Text normalized for BERT: [Chinese text]")
                
                return {
                    "language_code": language_code,
                    "variant": variant,
                    "original_text": original_text,
                    "normalized_text": normalized_text,
                    "confidence": confidence,
                    "mixed_language": mixed_language
                }
            
            else:
                # 纯英文或其他语言
                normalized_text = LanguageDetector.normalize_text_for_bert(text, 'en')
                return {
                    "language_code": "en",
                    "variant": "en",
                    "original_text": original_text,
                    "normalized_text": normalized_text,
                    "confidence": 0.9 if has_english else 0.7,
                    "mixed_language": False
                }
                        
        except Exception as e:
            logger.error(f"Enhanced language detection failed: {e}")
            return {
                "language_code": "en",
                "variant": "en",
                "original_text": original_text,
                "normalized_text": LanguageDetector.normalize_text_for_bert(text if 'text' in locals() else original_text, 'en'),
                "confidence": 0.5,
                "mixed_language": False
            }


class PipelineClassifier:
    """Streamlined classification component based on inference pipeline for RAG integration."""
    
    def __init__(self):
        """Initialize the pipeline classifier with BERT models."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.language_detector = LanguageDetector()
        
        # Model paths
        self.bert_a_path = os.path.join(
            os.path.dirname(__file__), '..', '..', 
            'bert_finetuned_A', 'classification_model', 'final'
        )
        self.bert_b_path = os.path.join(
            os.path.dirname(__file__), '..', '..', 
            'bert_finetuned_B', 'classification_model', 'final'
        )
        
        # 4-class label mapping (BERT A)
        self.class_4_mapping = {
            0: "general_inquiry",      # General inquiry - call BERT_B for detailed classification
            1: "trading_service",      # Trading service - call BERT_B for detailed classification  
            2: "unrelated_questions",  # Unrelated questions - no response
            3: "basic_crypto_knowledge" # Basic crypto knowledge - use RAG retrieval
        }
        
        # 30-class label mapping (BERT B) - only for categories 0 and 1
        self.class_30_mapping = {
            # Non-trading related (categories 0-25)
            0: "phone_call",
            1: "usdt_cleanliness_verification", 
            2: "usdt_source_verification",
            3: "stablecoin_ordinance_impact",
            4: "wallet_seed_phrase_management",
            5: "tainted_usdt_handling",
            6: "crypto_interest",
            7: "wallet_transfer_guidance",
            8: "account_opening_procedure",
            9: "wallet_type_comparison",
            10: "24h_store_address",
            11: "branch_locations_hours",
            12: "purchase_limit_clarification",
            13: "min_deposit_clarification",
            14: "specific_coin_availability",
            15: "transaction_fee",
            16: "crypto_transaction_inquiry",
            17: "deposit_source_clarification",
            18: "deposit_withdrawal_services",
            19: "online_bank_transfer_inquiry",
            20: "trading_process",
            21: "wallet_setup",
            22: "payment_inquiry",
            23: "group_chat",
            24: "cold_wallet_type_price",
            25: "network_support",
            
            # Trading related (categories 26-29)
            26: "rate_inquiry",
            27: "exchange_details", 
            28: "reservation_requirement",
            29: "make_reservation"
        }
        
        # Load models
        self._load_models()
    
    def _load_models(self):
        """Load BERT models for classification."""
        try:
            logger.info("Loading BERT_A model (4-class classification)...")
            self.tokenizer_a = AutoTokenizer.from_pretrained(self.bert_a_path)
            self.model_a = AutoModelForSequenceClassification.from_pretrained(self.bert_a_path)
            
            logger.info("Loading BERT_B model (30-class classification)...")
            self.tokenizer_b = AutoTokenizer.from_pretrained(self.bert_b_path)
            self.model_b = AutoModelForSequenceClassification.from_pretrained(self.bert_b_path)
            
            # Set device and evaluation mode
            self.model_a.to(self.device)
            self.model_b.to(self.device)
            self.model_a.eval()
            self.model_b.eval()
            
            logger.info(f"Models loaded successfully, using device: {self.device}")
            
        except Exception as e:
            logger.error(f"Model loading failed: {e}")
            raise
    
    def predict_4class(self, text: str) -> Tuple[int, float, str]:
        """Use BERT_A for 4-class prediction."""
        try:
            # 确保输入文本UTF-8编码安全
            safe_text = EncodingHandler.ensure_utf8(text)
            
            inputs = self.tokenizer_a(
                safe_text, 
                truncation=True, 
                padding=True, 
                max_length=512, 
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model_a(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
            
            label_name = self.class_4_mapping.get(predicted_class, "unknown")
            return predicted_class, confidence, label_name
            
        except Exception as e:
            logger.error(f"4-class prediction failed: {e}")
            return 3, 0.0, "basic_crypto_knowledge"  # Default to RAG on error
    
    def predict_30class(self, text: str) -> Tuple[int, float, str]:
        """Use BERT_B for 30-class prediction (only for categories 0 and 1)."""
        try:
            # 确保输入文本UTF-8编码安全
            safe_text = EncodingHandler.ensure_utf8(text)
            
            inputs = self.tokenizer_b(
                safe_text, 
                truncation=True, 
                padding=True, 
                max_length=512, 
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model_b(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
            
            label_name = self.class_30_mapping.get(predicted_class, "unknown")
            return predicted_class, confidence, label_name
            
        except Exception as e:
            logger.error(f"30-class prediction failed: {e}")
            return 0, 0.0, "phone_call"
    
    def classify_message(self, text: str) -> Dict[str, Any]:
        """
        Main classification method that determines routing strategy.
        
        Returns:
            Dict containing classification results, routing decision, and language information
        """
        try:
            # Step 0: UTF-8编码确保和损坏检测
            original_text = text
            
            # 确保输入是正确的UTF-8编码
            text = EncodingHandler.ensure_utf8(text)
            
            # 检测编码损坏
            corruption_info = EncodingHandler.detect_encoding_corruption(text)
            
            # 安全记录日志
            safe_text_display = EncodingHandler.safe_log_text(text)
            try:
                logger.info(f"Starting classification for text: {safe_text_display}")
            except UnicodeEncodeError:
                logger.info(f"Starting classification for text: [Chinese text]")
            logger.info(f"Original text length: {len(text)}, chars: {[ord(c) for c in text[:10]]}")
            
            if corruption_info["is_corrupted"]:
                logger.warning(f"Encoding corruption detected: {corruption_info}")
            
            # 检测编码损坏：如果文本主要由问号组成且长度较短，可能是中文编码损坏
            is_likely_corrupted = corruption_info["is_corrupted"]
            
            if is_likely_corrupted:
                logger.warning(f"Detected likely encoding corruption: {text} (type: {corruption_info['corruption_type']})")
                # 对于编码损坏的文本，我们直接标记为中文并强制使用备用分类逻辑
                # 这样BERT模型至少可以基于训练数据中的模式进行分类
                pass  # 继续使用损坏的文本，但会在语言检测中特殊处理
            
            # Step 1: 语言检测（带编码损坏处理）
            language_info = self.language_detector.detect_language(text)
            
            # 如果检测到编码损坏，强制设置为中文
            if is_likely_corrupted:
                logger.warning("Overriding language detection for corrupted text")
                language_info = {
                    "language_code": "zh",
                    "variant": "zh-hant",  # 香港项目默认繁体中文
                    "original_text": original_text,
                    "normalized_text": text,  # 保持损坏的文本用于BERT分类
                    "confidence": 0.8,
                    "mixed_language": False,
                    "encoding_corrupted": True,
                    "corruption_details": corruption_info
                }
            
            # 快速修复：如果检测到中文字符但结果是英文，强制纠正
            has_chinese_chars = any('\u4e00' <= char <= '\u9fff' for char in text)
            if has_chinese_chars and language_info['variant'] == 'en':
                logger.warning(f"Language detection corrected: Chinese chars detected but marked as English")
                language_info = {
                    "language_code": "zh",
                    "variant": "zh-hant",  # 香港项目默认繁体中文
                    "original_text": text,
                    "normalized_text": text,
                    "confidence": 0.8,
                    "mixed_language": False
                }
            
            # 如果文本既不包含中文字符，也可能是编码损坏，但被误判为英文
            # 这种情况下我们相信BERT模型的训练数据能处理
            if not has_chinese_chars and not is_likely_corrupted and language_info['variant'] == 'en':
                # 这是正常的英文文本，保持原样
                pass
            elif not has_chinese_chars and is_likely_corrupted:
                # 这是可能的编码损坏，但没有检测到中文字符，可能是损坏严重
                logger.warning("Potential severe encoding corruption detected")
            
            logger.info(f"Detected language: {language_info['variant']}")
            logger.info(f"Language confidence: {language_info['confidence']}")
            logger.info(f"Language code: {language_info['language_code']}")
            
            # 安全地记录normalized_text，确保编码正确
            try:
                norm_text_sample = language_info['normalized_text'][:50]
                safe_norm_display = EncodingHandler.safe_log_text(norm_text_sample)
                try:
                    logger.info(f"Normalized text: {safe_norm_display}")
                except UnicodeEncodeError:
                    logger.info(f"Normalized text: [Chinese text]")
                # 同时记录字符代码点以便调试
                char_codes = [ord(c) for c in norm_text_sample[:10]]
                logger.info(f"Normalized text char codes: {char_codes}")
            except Exception as e:
                logger.warning(f"Could not log normalized text: {e}")
            
            # 使用原始语言文本进行分类（BERT模型支持简体中文、繁体中文、英文）
            # 只需要确保编码安全，不需要语言转换
            normalized_text = EncodingHandler.ensure_utf8(language_info['normalized_text'])
            
            # Unicode标准化（可选，根据需要启用）
            # normalized_text = EncodingHandler.normalize_unicode(normalized_text, 'NFC')
            
            # Step 2: 4-class classification
            class_4, conf_4, label_4 = self.predict_4class(normalized_text)
            logger.info(f"4-class result: {label_4} (confidence: {conf_4:.3f})")
            
            result = {
                "input_text": text,
                "language_info": language_info,
                "bert_a_4class": {
                    "class_id": class_4,
                    "class_name": label_4,
                    "confidence": conf_4
                },
                "routing_decision": None,
                "bert_b_30class": None,
                "response_language": None,  # 新增：指定回复语言
                "language_preference": None  # 新增：语言偏好设置
            }
            
            # 确定回复语言偏好
            detected_lang = language_info.get('language_code', 'en')
            detected_variant = language_info.get('variant', 'en')
            
            if detected_lang == 'zh':
                # 中文输入，优先使用中文回复
                if detected_variant == 'zh-hant':
                    result["response_language"] = "zh-hant"  # 繁体中文
                    result["language_preference"] = "traditional_chinese"
                else:
                    result["response_language"] = "zh-hans"  # 简体中文  
                    result["language_preference"] = "simplified_chinese"
            else:
                # 英文或其他语言，使用英文回复
                result["response_language"] = "en"
                result["language_preference"] = "english"
            
            logger.info(f"Response language determined: {result['response_language']} (preference: {result['language_preference']})")
            
            # Determine routing based on 4-class result
            if class_4 == 0 or class_4 == 1:
                # Categories 0 or 1: Use BERT_B for detailed classification
                logger.info("Calling BERT_B for detailed classification...")
                class_30, conf_30, label_30 = self.predict_30class(text)
                
                result["bert_b_30class"] = {
                    "class_id": class_30,
                    "class_name": label_30,
                    "confidence": conf_30
                }
                result["routing_decision"] = "standard_answer"
                result["pipeline_confidence"] = (conf_4 + conf_30) / 2
                
                # 添加语言回复指令
                result["language_instructions"] = {
                    "response_template": LanguageResponseHandler.get_template_response(result, "thank_you"),
                    "rag_instruction": LanguageResponseHandler.get_language_instruction_for_rag(result),
                    "llm_instruction": LanguageResponseHandler.get_language_instruction_for_llm(result),
                    "use_chinese": LanguageResponseHandler.should_use_chinese_response(result)
                }
                
            elif class_4 == 2:
                # Category 2: Thank you
                result["routing_decision"] = "thank_you"  # 返回感谢信息（category 2）
                result["pipeline_confidence"] = conf_4
                
                # 添加感谢回复
                result["language_instructions"] = {
                    "response_template": LanguageResponseHandler.get_template_response(result, "no_response"),
                    "rag_instruction": None,
                    "llm_instruction": None,
                    "use_chinese": LanguageResponseHandler.should_use_chinese_response(result)
                }
                
            elif class_4 == 3:
                # Category 3: Use RAG retrieval (this is the key change)
                result["routing_decision"] = "rag_retrieval"
                result["pipeline_confidence"] = conf_4
                
                # 添加RAG语言指令
                result["language_instructions"] = {
                    "response_template": None,
                    "rag_instruction": LanguageResponseHandler.get_language_instruction_for_rag(result),
                    "llm_instruction": LanguageResponseHandler.get_language_instruction_for_llm(result),
                    "use_chinese": LanguageResponseHandler.should_use_chinese_response(result)
                }
                
            else:
                # Unknown category - default to RAG
                logger.warning(f"Unknown 4-class result: {class_4}, defaulting to RAG")
                result["routing_decision"] = "rag_retrieval"
                result["pipeline_confidence"] = conf_4
                
                # 添加默认语言指令
                result["language_instructions"] = {
                    "response_template": LanguageResponseHandler.get_template_response(result, "classification_error"),
                    "rag_instruction": LanguageResponseHandler.get_language_instruction_for_rag(result),
                    "llm_instruction": LanguageResponseHandler.get_language_instruction_for_llm(result),
                    "use_chinese": LanguageResponseHandler.should_use_chinese_response(result)
                }
            
            logger.info(f"Classification completed. Routing decision: {result['routing_decision']}")
            return result
            
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            # Default to RAG on error
            # 即使在错误情况下也尝试进行语言检测
            try:
                safe_text = EncodingHandler.ensure_utf8(text)
                language_info = self.language_detector.detect_language(safe_text)
            except:
                language_info = {
                    "language_code": "en",
                    "variant": "en",
                    "original_text": text,
                    "normalized_text": EncodingHandler.ensure_utf8(text)
                }
            
            return {
                "input_text": text,
                "language_info": language_info,
                "bert_a_4class": {
                    "class_id": 3,
                    "class_name": "basic_crypto_knowledge", 
                    "confidence": 0.0
                },
                "routing_decision": "rag_retrieval",
                "pipeline_confidence": 0.0,
                "error": str(e),
                "encoding_safe": True,
                "response_language": language_info.get('variant', 'en'),
                "language_preference": "english" if language_info.get('language_code', 'en') == 'en' else "chinese",
                "language_instructions": {
                    "response_template": LanguageResponseHandler.get_template_response({
                        "response_language": language_info.get('variant', 'en')
                    }, "error"),
                    "rag_instruction": LanguageResponseHandler.get_language_instruction_for_rag({
                        "response_language": language_info.get('variant', 'en')
                    }),
                    "llm_instruction": LanguageResponseHandler.get_language_instruction_for_llm({
                        "response_language": language_info.get('variant', 'en')
                    }),
                    "use_chinese": language_info.get('language_code', 'en') == 'zh'
                }
            }


# Global instance
_pipeline_classifier = None

def get_pipeline_classifier() -> PipelineClassifier:
    """Get the global pipeline classifier instance."""
    global _pipeline_classifier
    if _pipeline_classifier is None:
        _pipeline_classifier = PipelineClassifier()
    return _pipeline_classifier