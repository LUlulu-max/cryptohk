from typing import List, Dict, Any, Optional, Tuple
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document as LangChainDocument
import time
import os
import re
from dotenv import load_dotenv
from langdetect import detect
from zhconv import convert

# Load environment variables
load_dotenv("config/.env")
from src.utils.logging import setup_logging, get_logger


# Setup logging
setup_logging()
logger = get_logger(__name__)

class ResponseHandler:
    """处理不同分类的响应策略"""
    
    def __init__(self):
        self.llm = None
        self._initialize_llm()
    
    def _initialize_llm(self):
        """初始化LLM模型"""
        try:
            self.llm = Ollama(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
                model=os.getenv("OLLAMA_MODEL", "gemma3:latest"),
                temperature=0.1,
                top_p=0.9,
                top_k=10,
                repeat_penalty=1.1,
                num_predict=256
            )
        except Exception as e:
            logger.error(f"Error initializing Ollama: {e}")
            raise
    
    def handle_response(self, query: str, category: int, context: str = None, language_info: dict = None) -> str:
        """
        根据分类处理响应
        category:
        - 0: 使用知识库回答
        - 1: 使用知识库回答
        - 2: 返回"Thank you for your inquiry"
        - 3: 使用gemma3生成加密货币基础知识回答
        """
        # 优先使用传入的语言信息，避免重复检测
        if language_info and 'variant' in language_info:
            lang_variant = language_info['variant']
            logger.info(f"Using provided language variant: {lang_variant}")
        else:
            # 只在没有语言信息时才重新检测
            _, lang_variant = self.language_detector.detect_language(query)
            logger.info(f"Detected language variant: {lang_variant}")
        
        # 强制记录语言使用情况
        logger.info(f"Processing category {category} with CONFIRMED language: {lang_variant}")
        
        if category == 2:
            # 根据语言返回感谢信息
            thank_you_messages = {
                'en': "Thank you for your inquiry. How can we help you?",
                'zh-hans': "感谢您的咨询。我们能帮您什么？",
                'zh-hant': "感謝您的諮詢。我們能幫您什麼？"
            }
            response = thank_you_messages.get(lang_variant, thank_you_messages['en'])
            logger.info(f"Returning thank you message in {lang_variant}: {response}")
            return response
        
        elif category == 3:
            # 使用gemma3生成加密货币基础知识
            logger.info(f"Generating crypto knowledge response in {lang_variant}")
            template = self._get_crypto_knowledge_template(lang_variant)
            prompt = template.format(question=query)
            
            # 强制确保模型按照指定语言回答
            if lang_variant == 'zh-hans':
                prompt += "\n\n重要提醒：请务必使用简体中文回答，不要使用英文。"
            elif lang_variant == 'zh-hant':
                prompt += "\n\n重要提醒：請務必使用繁體中文回答，不要使用英文。"
            else:
                prompt += "\n\nImportant: Please respond in English only."
            
            logger.info(f"Generated prompt with language enforcement for: {lang_variant}")
            try:
                response = self.llm.invoke(prompt)
                
                # 验证回复语言是否正确
                response_text = response.strip()
                has_chinese = any('\u4e00' <= char <= '\u9fff' for char in response_text)
                
                # 语言一致性检查和纠正
                if lang_variant.startswith('zh') and not has_chinese:
                    logger.warning(f"Category 3: Expected Chinese response but got non-Chinese. Attempting correction...")
                    correction_prompt = f"请将以下回答翻译成{'简体中文' if lang_variant == 'zh-hans' else '繁體中文'}，保持原意不变：{response_text}"
                    try:
                        corrected_response = self.llm.invoke(correction_prompt)
                        logger.info(f"Category 3: Successfully corrected to {lang_variant}")
                        return corrected_response.strip()
                    except:
                        logger.error("Category 3: Language correction failed")
                        
                elif not lang_variant.startswith('zh') and has_chinese:
                    logger.warning(f"Category 3: Expected English response but got Chinese. Attempting correction...")
                    try:
                        correction_prompt = f"Please translate the following answer to English while keeping the original meaning: {response_text}"
                        corrected_response = self.llm.invoke(correction_prompt)
                        logger.info(f"Category 3: Successfully corrected to English")
                        return corrected_response.strip()
                    except:
                        logger.error("Category 3: Language correction failed")
                
                logger.info(f"LLM generated response in {lang_variant}: {response_text[:50]}...")
                return response_text
            except Exception as e:
                logger.error(f"Error generating response: {e}")
                return self._get_fallback_message(lang_variant)
        
        else:  # category 0 or 1
            # 使用知识库回答，但需要根据语言进行处理
            logger.info(f"Processing knowledge base response in {lang_variant}")
            if not context:
                logger.warning("No context provided for knowledge base response")
                return self._get_fallback_message(lang_variant)
            
            # 对知识库内容进行语言感知的处理
            return self._process_knowledge_base_response(query, context, lang_variant)
    
    def _get_crypto_knowledge_template(self, lang_variant: str) -> str:
        """获取加密货币知识生成的模板"""
        templates = {
            'en': """You are a cryptocurrency expert. Please provide a concise and informative answer about cryptocurrency basics in English.

Question: {question}

Guidelines:
1. Answer in English only
2. Focus on fundamental concepts
3. Be accurate and educational
4. Keep the response clear and simple
5. Avoid technical jargon unless necessary
6. Provide practical examples when helpful

Expert Response in English:""",
            
            'zh-hans': """你是一位加密货币专家。请用简体中文提供一个简洁而有信息量的加密货币基础知识回答。

问题: {question}

指导原则:
1. 必须用简体中文回答
2. 专注于基本概念
3. 确保准确性和教育性
4. 保持回答清晰简单
5. 除非必要，避免技术术语
6. 适时提供实用例子

简体中文专家回答:""",
            
            'zh-hant': """你是一位加密貨幣專家。請用繁體中文提供一個簡潔而有信息量的加密貨幣基礎知識回答。

問題: {question}

指導原則:
1. 必須用繁體中文回答
2. 專注於基本概念
3. 確保準確性和教育性
4. 保持回答清晰簡單
5. 除非必要，避免技術術語
6. 適時提供實用例子

繁體中文專家回答:"""
        }
        return templates.get(lang_variant, templates['en'])
    
    def _process_knowledge_base_response(self, query: str, context: str, lang_variant: str) -> str:
        """处理知识库回答，确保语言一致性"""
        try:
            # 根据检测到的语言使用相应的提示模板
            template = self._get_knowledge_base_template(lang_variant)
            prompt = template.format(question=query, context=context)
            
            # 强制确保模型按照指定语言回答
            if lang_variant == 'zh-hans':
                prompt += "\n\n重要提醒：请务必使用简体中文回答，不要使用英文。"
            elif lang_variant == 'zh-hant':
                prompt += "\n\n重要提醒：請務必使用繁體中文回答，不要使用英文。"
            else:
                prompt += "\n\nImportant: Please respond in English only."
            
            logger.info(f"Using knowledge base template for CONFIRMED language: {lang_variant}")
            
            response = self.llm.invoke(prompt)
            
            # 验证回复语言是否正确
            response_text = response.strip()
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in response_text)
            
            if lang_variant.startswith('zh') and not has_chinese:
                logger.warning(f"Expected Chinese response but got non-Chinese. Attempting correction...")
                # 如果期望中文但得到非中文，再次尝试
                correction_prompt = f"请将以下回答翻译成{'简体中文' if lang_variant == 'zh-hans' else '繁體中文'}：{response_text}"
                try:
                    corrected_response = self.llm.invoke(correction_prompt)
                    return corrected_response.strip()
                except:
                    pass
            elif not lang_variant.startswith('zh') and has_chinese:
                logger.warning(f"Expected English response but got Chinese. Attempting correction...")
                # 如果期望英文但得到中文，再次尝试
                try:
                    correction_prompt = f"Please translate the following answer to English: {response_text}"
                    corrected_response = self.llm.invoke(correction_prompt)
                    return corrected_response.strip()
                except:
                    pass
            
            return response_text
        except Exception as e:
            logger.error(f"Error processing knowledge base response: {e}")
            # 如果处理失败，返回原始context或fallback消息
            return context if context else self._get_fallback_message(lang_variant)
    
    def _get_knowledge_base_template(self, lang_variant: str) -> str:
        """获取知识库回答的模板"""
        templates = {
            'en': """You are a cryptocurrency expert. Based on the provided context from our knowledge base, please provide a clear and helpful answer to the user's question in English.

Context from Knowledge Base:
{context}

User Question: {question}

Guidelines:
1. Answer in English only
2. Use the context information to provide accurate answers
3. Be concise and helpful
4. If the context doesn't fully answer the question, acknowledge this
5. Maintain a professional tone

Expert Response in English:""",
            
            'zh-hans': """你是一位加密货币专家。基于我们知识库提供的上下文，请用简体中文为用户的问题提供清晰有用的回答。

知识库上下文：
{context}

用户问题：{question}

指导原则：
1. 必须用简体中文回答
2. 使用上下文信息提供准确答案
3. 保持简洁有用
4. 如果上下文不能完全回答问题，请说明这一点
5. 保持专业语调

简体中文专家回答：""",
            
            'zh-hant': """你是一位加密貨幣專家。基於我們知識庫提供的上下文，請用繁體中文為用戶的問題提供清晰有用的回答。

知識庫上下文：
{context}

用戶問題：{question}

指導原則：
1. 必須用繁體中文回答
2. 使用上下文信息提供準確答案
3. 保持簡潔有用
4. 如果上下文不能完全回答問題，請說明這一點
5. 保持專業語調

繁體中文專家回答："""
        }
        return templates.get(lang_variant, templates['en'])

    def _get_fallback_message(self, lang_variant: str) -> str:
        """获取fallback消息"""
        messages = {
            'en': "I don't have specific information about that topic. Could you please rephrase your question or ask about cryptocurrency basics?",
            'zh-hans': "我没有关于该主题的具体信息。您能换个方式提问，或询问加密货币基础知识吗？",
            'zh-hant': "我沒有關於該主題的具體信息。您能換個方式提問，或詢問加密貨幣基礎知識嗎？"
        }
        return messages.get(lang_variant, messages['en'])


class OllamaLLM:
    """Wrapper for Ollama LLM."""
    
    def __init__(self):
        self.llm = None
        self.language_detector = LanguageDetector()
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize Ollama LLM."""
        try:
            self.llm = Ollama(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
                model=os.getenv("OLLAMA_MODEL", "gemma3:latest"),
                temperature=0.1,  # Low temperature for factual responses
                top_p=0.9,
                top_k=40,
                repeat_penalty=1.1,
                num_predict=256  # Cap the number of generated tokens at 64
            )
            print(f"Initialized Ollama with model: {os.getenv('OLLAMA_MODEL', 'gemma3:latest')}")
        except Exception as e:
            print(f"Error initializing Ollama: {e}")
            raise
    
    def generate_response(self, prompt: str) -> str:
        """Generate response from Ollama."""
        
        try:
            # 检测 prompt 中的语言来确保正确回答
            _, lang_variant = self.language_detector.detect_language(prompt)
            logger.info(f"OllamaLLM: Generating response for language: {lang_variant}")
            
            # 根据检测到的语言添加语言强制指令
            if lang_variant == 'zh-hans':
                prompt += "\n\n重要提醒：请务必使用简体中文回答，不要使用英文。"
            elif lang_variant == 'zh-hant':
                prompt += "\n\n重要提醒：請務必使用繁體中文回答，不要使用英文。"
            else:
                prompt += "\n\nImportant: Please respond in English only."
            
            response = self.llm(prompt)  # 直接调用，这是LangChain Ollama的正确方式
            
            return response.strip()
            
        except Exception as e:
            print(f"Error generating response: {e}")
            # 检测问题的语言
            _, lang_variant = self.language_detector.detect_language(prompt)
            
            # 根据语言返回相应的fallback消息
            fallback_messages = {
                'en': "I don't have specific information about that topic. Could you rephrase your question or ask about cryptocurrency basics, blockchain technology, or DeFi protocols?",
                'zh-hans': "我的知识库中没有这个主题的具体信息。您可以换个方式提问，或者询问有关加密货币基础知识、区块链技术或DeFi协议的问题。",
                'zh-hant': "我的知識庫中沒有這個主題的具體信息。您可以換個方式提問，或者詢問有關加密貨幣基礎知識、區塊鏈技術或DeFi協議的問題。"
            }
            
            return os.getenv("FALLBACK_RESPONSE", fallback_messages.get(lang_variant, fallback_messages['en']))
    
    def check_health(self) -> bool:
        """Check if Ollama is healthy."""
        try:
            test_response = self.llm.invoke("what is the capital of germany?")
            logger.info(f"Ollama health check response: {test_response}")
            return bool(test_response)
        except:
            return False


class LanguageDetector:
    """Detect and handle different languages."""
    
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
    
    @staticmethod
    def detect_language(text: str) -> Tuple[str, str]:
        """
        简化但精准的语言检测方法，返回元组格式以保持向后兼容
        
        逻辑：
        1. 如果包含中文字符，根据简繁体特征判断 zh-hans 或 zh-hant
        2. 如果全是英文，返回 en
        3. 中英混合时，以中文部分的简繁体特征为准
        
        返回: (language_code, variant)
        language_code: 'en', 'zh'
        variant: 'en', 'zh-hans', 'zh-hant'
        """
        try:
            # 清理文本
            text = text.strip()
            if not text:
                return 'en', 'en'
            
            # 统计字符类型
            chinese_chars = 0
            english_chars = 0
            traditional_score = 0
            simplified_score = 0
            cantonese_score = 0
            
            # 分析每个字符
            for char in text:
                # 跳过数字和标点
                if char in '0123456789.,!?;:()[]{}"\'-/@#$%^&*+=<>|\\`~_ \t\n':
                    continue
                
                # 检查是否为中文字符
                if '\u4e00' <= char <= '\u9fff':
                    chinese_chars += 1
                    
                    # 繁体中文特征检测
                    if char in LanguageDetector.TRADITIONAL_CHINESE_CHARS:
                        traditional_score += 2
                        
                        # 粤语特有字符给额外分数
                        if char in ['係', '嘅', '咗', '喺', '佢', '咁', '啲', '嗰', '咩', '咪', '咋', '啫', '嘢', '冇',
                                  '乜', '嚟', '攞', '搵', '諗', '睇', '聽', '講', '俾', '畀', '唔', '啦', '囉', '㗎', '喇']:
                            cantonese_score += 3
                    
                    # 简体中文特征检测
                    if char in LanguageDetector.SIMPLIFIED_CHINESE_CHARS:
                        simplified_score += 2
                
                elif char.isalpha():
                    english_chars += 1
            
            # 判断语言
            if chinese_chars > 0:
                # 包含中文字符，判断简繁体
                total_traditional_score = traditional_score + cantonese_score
                
                if total_traditional_score > simplified_score:
                    # 繁体中文/粤语
                    return 'zh', 'zh-hant'
                elif simplified_score > 0:
                    # 简体中文
                    return 'zh', 'zh-hans'
                else:
                    # 没有明显特征，使用备选判断
                    try:
                        # 使用 zhconv 转换测试
                        hant_text = convert(text, 'zh-hant')
                        hans_text = convert(text, 'zh-hans')
                        
                        if text == hant_text and text != hans_text:
                            return 'zh', 'zh-hant'
                        elif text == hans_text and text != hant_text:
                            return 'zh', 'zh-hans'
                        else:
                            # 使用 langdetect 或默认判断
                            try:
                                lang = detect(text)
                                if lang == 'zh':
                                    # 香港项目，默认繁体
                                    return 'zh', 'zh-hant'
                                else:
                                    return 'zh', 'zh-hans'
                            except:
                                # 默认为繁体（香港项目）
                                return 'zh', 'zh-hant'
                    except:
                        # 转换失败，默认为繁体
                        return 'zh', 'zh-hant'
            else:
                # 纯英文
                return 'en', 'en'
                        
        except:
            return 'en', 'en'  # 默认返回英文

class PromptManager:
    """Manage prompts for different scenarios and languages."""
    
    def __init__(self):
        self.language_detector = LanguageDetector()
        self.templates = self._initialize_templates()
        self._initialize_query_reformulation_templates()
    
    def _initialize_templates(self) -> Dict[str, Dict[str, PromptTemplate]]:
        """初始化不同语言的模板"""
        return {
            'en': {
                'expert': PromptTemplate(
                    input_variables=["context", "question", "chat_history"],
                    template="""You are the premier cryptocurrency expert representing Crypto HK. You must provide a CONCISE response that fits within 64 tokens. Be direct and prioritize the most important information.

Context from knowledge base:
{context}

Previous conversation (if any):
{chat_history}

Current question: {question}

Guidelines:
1. Be extremely concise but maintain expertise
2. Focus on one key insight or action
3. Skip standard introductions
4. Omit unnecessary formatting
5. Consider conversation context if relevant

Expert Response:"""
                ),
                'fallback': PromptTemplate(
                    input_variables=["question", "chat_history"],
                    template="""You are Crypto HK's expert. Provide a CONCISE response within 64 tokens when specific information is unavailable.

Previous conversation (if any):
{chat_history}

Current question: "{question}"

Guidelines:
1. Give one key insight from general knowledge
2. Suggest one specific next step
3. Be direct and brief
4. Skip formatting
5. Consider conversation context if relevant

Expert Response:"""
                )
            },
            'zh-hans': {
                'expert': PromptTemplate(
                    input_variables=["context", "question", "chat_history"],
                    template="""你是Crypto HK的首席加密货币专家。请用简体中文提供简洁的回答，确保回答不超过64个token。直接切入重点，优先提供最重要的信息。

知识库上下文:
{context}

之前的对话(如果有):
{chat_history}

当前问题: {question}

指导原则:
1. 保持专业性的同时尽量简洁
2. 专注于一个关键见解或行动建议
3. 省略标准开场白
4. 避免不必要的格式
5. 如果相关，考虑对话上下文

专家回答:"""
                ),
                'fallback': PromptTemplate(
                    input_variables=["question", "chat_history"],
                    template="""你是Crypto HK的专家。当没有具体信息时，请用简体中文提供简洁的回答，确保不超过64个token。

之前的对话(如果有):
{chat_history}

当前问题: "{question}"

指导原则:
1. 提供一个来自通用知识的关键见解
2. 建议一个具体的下一步行动
3. 直接且简短
4. 省略格式
5. 如果相关，考虑对话上下文

专家回答:"""
                )
            },
            'zh-hant': {
                'expert': PromptTemplate(
                    input_variables=["context", "question", "chat_history"],
                    template="""你是Crypto HK的首席加密貨幣專家。請用繁體中文提供簡潔的回答，確保回答不超過64個token。直接切入重點，優先提供最重要的信息。

知識庫上下文:
{context}

之前的對話(如果有):
{chat_history}

當前問題: {question}

指導原則:
1. 保持專業性的同時儘量簡潔
2. 專注於一個關鍵見解或行動建議
3. 省略標準開場白
4. 避免不必要的格式
5. 如果相關，考慮對話上下文

專家回答:"""
                ),
                'fallback': PromptTemplate(
                    input_variables=["question", "chat_history"],
                    template="""你是Crypto HK的專家。當沒有具體信息時，請用繁體中文提供簡潔的回答，確保不超過64個token。

之前的對話(如果有):
{chat_history}

當前問題: "{question}"

指導原則:
1. 提供一個來自通用知識的關鍵見解
2. 建議一個具體的下一步行動
3. 直接且簡短
4. 省略格式
5. 如果相關，考慮對話上下文

專家回答:"""
                )
            }
        }
    
    def _initialize_query_reformulation_templates(self):
        """初始化查询重构模板"""
        self.query_reformulation_templates = {
            'en': PromptTemplate(
                input_variables=["chat_history", "current_question"],
                template="""Task: Replace pronouns and references with specific entities from the chat history.

Chat History:
{chat_history}

Current Question: {current_question}

Rules:
- Only use entity names that actually appear in the chat history
- Replace pronouns and references with specific entities:
  * "it", "this", "that" → the last discussed main topic
  * "one", "two" → the specific item being discussed (e.g., "one wallet" → "one hardware wallet")
  * "he", "they" → specific person or group mentioned
- Keep question's original intent and structure
- Maintain the same level of formality
- Output only the reformulated question without explanations

Examples:
History: "What is a cold wallet?" → "A cold wallet is a secure hardware device..."
Question: "Can I buy one?" → "Can I buy a cold wallet?"

History: "What's Bitcoin?" → "Bitcoin is a cryptocurrency..."
Question: "Is it safe?" → "Is Bitcoin safe?"

Updated Question:"""
            ),
            'zh-hans': PromptTemplate(
                input_variables=["chat_history", "current_question"],
                template="""任务：将代词和指代词替换为对话历史中的具体实体。

对话历史：
{chat_history}

当前问题：{current_question}

规则：
- 仅使用对话历史中实际出现的实体名称
- 替换代词和指代词为具体实体：
  * "它"、"这个"、"那个" → 上一个讨论的主要话题
  * "一个"、"两个" → 具体讨论的物品（如"一个钱包" → "一个冷钱包"）
  * "他"、"他们" → 提到的具体人或群体
- 保持问题原有的语气和结构
- 维持相同的正式程度
- 只输出重构后的问题，不要解释

示例：
历史："什么是冷钱包？" → "冷钱包是一种安全的硬件设备..."
问题："可以买一个吗？" → "可以买一个冷钱包吗？"

历史："比特币是什么？" → "比特币是一种加密货币..."
问题："它安全吗？" → "比特币安全吗？"

重构后的问题："""
            ),
            'zh-hant': PromptTemplate(
                input_variables=["chat_history", "current_question"],
                template="""任務：將代詞和指代詞替換為對話歷史中的具體實體。

對話歷史：
{chat_history}

當前問題：{current_question}

規則：
- 僅使用對話歷史中實際出現的實體名稱
- 替換代詞和指代詞為具體實體：
  * 「它」、「這個」、「那個」→ 上一個討論的主要話題
  * 「一個」、「兩個」→ 具體討論的物品（如「一個錢包」→「一個冷錢包」）
  * 「他」、「他們」→ 提到的具體人或群體
- 保持問題原有的語氣和結構
- 維持相同的正式程度
- 只輸出重構後的問題，不要解釋

示例：
歷史：「什麼是冷錢包？」→「冷錢包是一種安全的硬件設備...」
問題：「可以買一個嗎？」→「可以買一個冷錢包嗎？」

歷史：「比特幣是什麼？」→「比特幣是一種加密貨幣...」
問題：「它安全嗎？」→「比特幣安全嗎？」

重構後的問題："""
            )
        }
    
    def get_query_reformulation_prompt(self, chat_history: str, current_question: str, lang_variant: str = "en") -> str:
        """Get prompt for reformulating user query with context in the appropriate language."""
        template = self.query_reformulation_templates.get(lang_variant, self.query_reformulation_templates['en'])
        return template.format(
            chat_history=chat_history,
            current_question=current_question
        )
    
    def get_crypto_expert_prompt(self, context: str, question: str, chat_history: str = "", lang_variant: str = None) -> str:
        """Get the main crypto expert prompt with chat history in the appropriate language."""
        # 优先使用传入的语言变体，避免重复检测
        if not lang_variant:
            _, lang_variant = self.language_detector.detect_language(question)
        
        logger.info(f"Creating crypto expert prompt for SPECIFIED language: {lang_variant}")
        
        # 获取相应语言的模板
        template = self.templates.get(lang_variant, self.templates['en'])['expert']
        
        # 如果是中文对话历史，确保使用正确的简繁体版本
        if chat_history and lang_variant.startswith('zh'):
            chat_history = convert(chat_history, lang_variant)
        
        # 根据语言设置默认对话历史文本
        if not chat_history:
            if lang_variant == 'en':
                chat_history = "No previous conversation."
            elif lang_variant == 'zh-hans':
                chat_history = "没有之前的对话。"
            else:  # zh-hant
                chat_history = "沒有之前的對話。"
        
        prompt = template.format(
            context=context,
            question=question,
            chat_history=chat_history
        )
        
        # 强制确保模型按照指定语言回答
        if lang_variant == 'zh-hans':
            prompt += "\n\n重要提醒：请务必使用简体中文回答，不要使用英文。"
        elif lang_variant == 'zh-hant':
            prompt += "\n\n重要提醒：請務必使用繁體中文回答，不要使用英文。"
        else:
            prompt += "\n\nImportant: Please respond in English only."
        
        return prompt
    
    def get_fallback_prompt(self, question: str, chat_history: str = "", lang_variant: str = None) -> str:
        """Get fallback prompt with chat history in the appropriate language."""
        # 优先使用传入的语言变体，避免重复检测
        if not lang_variant:
            _, lang_variant = self.language_detector.detect_language(question)
        
        logger.info(f"Creating fallback prompt for SPECIFIED language: {lang_variant}")
        
        # 获取相应语言的模板
        template = self.templates.get(lang_variant, self.templates['en'])['fallback']
        
        # 如果是中文对话历史，确保使用正确的简繁体版本
        if chat_history and lang_variant.startswith('zh'):
            chat_history = convert(chat_history, lang_variant)
        
        # 根据语言设置默认对话历史文本
        if not chat_history:
            if lang_variant == 'en':
                chat_history = "No previous conversation."
            elif lang_variant == 'zh-hans':
                chat_history = "没有之前的对话。"
            else:  # zh-hant
                chat_history = "沒有之前的對話。"
        
        prompt = template.format(
            question=question,
            chat_history=chat_history
        )
        
        # 强制确保模型按照指定语言回答
        if lang_variant == 'zh-hans':
            prompt += "\n\n重要提醒：请务必使用简体中文回答，不要使用英文。"
        elif lang_variant == 'zh-hant':
            prompt += "\n\n重要提醒：請務必使用繁體中文回答，不要使用英文。"
        else:
            prompt += "\n\nImportant: Please respond in English only."
        
        return prompt
    


class ContextFormatter:
    """Format retrieved context for the LLM."""
    
    @staticmethod
    def format_context(search_results: List[Dict[str, Any]]) -> str:
        """Format search results into context string."""
        if not search_results:
            return ""
        
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            content = result.get("content", "")
            metadata = result.get("metadata", {})
            score = result.get("score", 0)
            
            # Format source information
            source_info = []
            if "filename" in metadata:
                source_info.append(f"Source: {metadata['filename']}")
            if "document_type" in metadata:
                source_info.append(f"Type: {metadata['document_type']}")
            if "year" in metadata:
                source_info.append(f"Year: {metadata['year']}")
            
            source_str = " | ".join(source_info) if source_info else "Unknown source"
            
            context_parts.append(
                f"[Context {i}] ({source_str}) [Relevance: {score:.2f}]\n{content}\n"
            )
        
        return "\n".join(context_parts)
    
    @staticmethod
    def extract_sources(search_results: List[Dict[str, Any]]) -> List[str]:
        """Extract source references from search results."""
        sources = []
        
        for result in search_results:
            metadata = result.get("metadata", {})
            
            if "filename" in metadata:
                source = metadata["filename"]
                if "document_type" in metadata:
                    source += f" ({metadata['document_type']})"
                sources.append(source)
            elif "source" in metadata:
                sources.append(metadata["source"])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_sources = []
        for source in sources:
            if source not in seen:
                seen.add(source)
                unique_sources.append(source)
        
        return unique_sources[:5]  # Limit to top 5 sources
