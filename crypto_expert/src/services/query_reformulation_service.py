"""
Query reformulation service for context-aware question processing
查询重构服务，用于处理需要上下文理解的问题
"""
from typing import Optional
from src.rag.llm import OllamaLLM, PromptManager
from src.services.chat_history_integration import chat_history_integration
from src.utils.logging import get_logger
import re

logger = get_logger(__name__)

class QueryReformulationService:
    def extract_entities(self, text: str) -> list:
        """
        只提取实体名（如“比特币”、“冷钱包”等），不分割整句定义。
        支持中英文实体，优先提取第一个实体。
        """
        # 定义实体词汇
        entity_patterns = [
            r'(比特币|以太坊|区块链|加密货币|数字货币|DeFi|冷钱包|热钱包|硬件钱包|纸钱包|钱包|交易所|挖矿|矿机|私钥|公钥)',
            r'(比特幣|以太坊|區塊鏈|加密貨幣|數字貨幣|冷錢包|熱錢包|硬件錢包|紙錢包|錢包|交易所|挖礦|礦機|私鑰|公鑰)',
            r'(Bitcoin|Ethereum|blockchain|cryptocurrency|cold wallet|hot wallet|hardware wallet|paper wallet|wallet|exchange|mining|miner|private key|public key)'
        ]
        entities = []
        for pattern in entity_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities.extend(matches)
        # 去重并只返回实体名
        return list(dict.fromkeys([e for e in entities if e]))
    """查询重构服务"""
    
    def __init__(self):
        self.llm = OllamaLLM()
        self.prompt_manager = PromptManager()
        self.chat_history_integration = chat_history_integration
    
    def reformulate_query(self, original_query: str, conversation_id: str, language_info: dict = None) -> str:
        """
        基于对话历史重构查询
        
        Args:
            original_query: 原始用户查询
            conversation_id: 对话ID
            language_info: 语言信息
            
        Returns:
            重构后的查询（如果不需要重构则返回原查询）
        """
        try:
            # 检查是否需要重构
            if not self.chat_history_integration.needs_query_reformulation(original_query, conversation_id):
                logger.info(f"Query does not need reformulation: {original_query}")
                return original_query
            
            # 获取语言变体
            lang_variant = "en"
            if language_info and "variant" in language_info:
                lang_variant = language_info["variant"]
            
            # 获取对话历史（传入语言变体）
            chat_history = self.chat_history_integration.get_conversation_context(conversation_id, limit=10, lang_variant=lang_variant)
            
            # 多语言的"无历史记录"消息
            no_history_messages = {
                "en": "No previous conversation history.",
                "zh-hans": "没有之前的对话历史记录。",
                "zh-hant": "沒有之前的對話歷史記錄。"
            }
            no_history_msg = no_history_messages.get(lang_variant, no_history_messages["en"])
            
            if chat_history == no_history_msg:
                logger.info("No chat history available for reformulation")
                return original_query
            
            # 创建重构提示
            reformulation_prompt = self._create_reformulation_prompt(
                chat_history, original_query, lang_variant
            )
            
            # 调用LLM进行查询重构
            logger.info(f"Reformulating query with LLM: {original_query[:50]}...")
            
            # 使用LLM的invoke方法而不是generate_response
            reformulated = self.llm.llm.invoke(reformulation_prompt)
            
            # 记录LLM的原始响应
            logger.info(f"LLM raw response: '{reformulated}'")
            
            # 清理和验证重构结果
            reformulated = self._clean_reformulated_query(reformulated.strip())
            
            # 记录清理后的结果
            logger.info(f"Cleaned reformulation: '{reformulated}'")
            
            # 验证重构是否有意义
            if self._is_valid_reformulation(original_query, reformulated):
                    logger.info(f"Query reformulated: '{original_query}' -> '{reformulated}'")
                    return reformulated
            else:
                    # 自动后处理：如原问题有代词，且chat_history能提取实体，则自动补全
                    pronouns = ['它', '这个', '那个', '一个', '他', 'it', 'this', 'that', 'one', 'he']
                    if any(pronoun in original_query for pronoun in pronouns):
                        entities = self.extract_entities(chat_history)
                    if entities:
                            # 只替换第一个代词为第一个实体
                            entity = entities[0]
                            import re
                            # 构造正则，替换第一个代词
                            pronoun_pattern = r'(' + '|'.join(map(re.escape, pronouns)) + r')'
                            new_query = re.sub(pronoun_pattern, entity, original_query, count=1)
                            logger.info(f"Auto post-processed reformulation: '{original_query}' -> '{new_query}'")
                            return new_query
                    logger.warning(f"Reformulation invalid, using original: {reformulated}")
            return original_query
                
        except Exception as e:
            logger.error(f"Error in query reformulation: {e}")
            return original_query
    
    def _create_reformulation_prompt(self, chat_history: str, current_question: str, lang_variant: str) -> str:
        """创建查询重构提示"""
        return self.prompt_manager.get_query_reformulation_prompt(chat_history, current_question, lang_variant)
    
    def _clean_reformulated_query(self, reformulated: str) -> str:
        """清理重构后的查询"""
        import re
        
        # 首先去除前后空白
        reformulated = reformulated.strip()
        
        # 检查是否是垃圾响应或指导文本
        junk_patterns = [
            r'^[），。、；：！？\s]+$',  # 只有标点符号
            r'^[）），、。；：！？\s]*保持[^？]*[。]?$',  # 以"保持"开头的指令性文本
            r'^[）），、。；：！？\s]*简洁[^？]*[。]?$',  # 包含"简洁"的指令性文本
            r'^[）），、。；：！？\s]*独立[^？]*[。]?$',  # 包含"独立"的指令性文本
            r'^[）），、。；：！？\s]*規則[^？]*[。]?$',  # 包含"規則"的指令性文本（繁体）
            r'^[）），、。；：！？\s]*指導[^？]*[。]?$',  # 包含"指導"的指令性文本（繁体）
        ]
        
        for pattern in junk_patterns:
            if re.match(pattern, reformulated):
                return ""  # 返回空字符串表示无效
        
        # 处理解释性开头，提取引号内的真正问题
        if reformulated.startswith(('根据对话历史', '根據對話歷史', 'Based on the conversation history')):
            # 查找引号内的内容
            quote_patterns = [
                r'"([^"]+)"',  # 双引号
                r'"([^"]+)"',  # 中文双引号
                r'「([^」]+)」', # 中文书名号
                r'『([^』]+)』', # 中文单书名号
            ]
            
            for pattern in quote_patterns:
                match = re.search(pattern, reformulated)
                if match:
                    extracted = match.group(1).strip()
                    if len(extracted) > 3:  # 确保提取的内容有意义
                        reformulated = extracted
                        break
        
        # 移除常见的前缀
        prefixes_to_remove = [
            "重构后的问题：", "重構後的問題：", "Reformulated Question:",
            "重构问题：", "重構問題：", "问题：", "問題：", "Question:",
            "答案：", "Answer:", "The answer is:",
        ]
        
        for prefix in prefixes_to_remove:
            if reformulated.startswith(prefix):
                reformulated = reformulated[len(prefix):].strip()
                break
        
        # 移除可能的引号包围
        reformulated = reformulated.strip('"\'""''')
        
        # 处理包含冒号的情况
        if '：' in reformulated:
            parts = reformulated.split('：', 1)
            if len(parts) > 1 and len(parts[1].strip()) > 0:
                reformulated = parts[1].strip()
        elif ':' in reformulated:
            parts = reformulated.split(':', 1)
            if len(parts) > 1 and len(parts[1].strip()) > 0:
                reformulated = parts[1].strip()
        
        # 再次检查是否是垃圾文本
        for pattern in junk_patterns:
            if re.match(pattern, reformulated):
                return ""  # 返回空字符串表示无效
        
        # 确保以适当的标点结尾
        if reformulated and not reformulated.endswith(('?', '？', '.', '。')):
            if any('\u4e00' <= char <= '\u9fff' for char in reformulated):
                # 中文内容
                if any(word in reformulated for word in ['可以', '能', '怎么', '如何', '什么', '哪', '吗']):
                    reformulated += "？"
                else:
                    reformulated += "。"
            else:
                # 英文内容
                if any(word in reformulated.lower() for word in ['can', 'how', 'what', 'where', 'when', 'why']):
                    reformulated += "?"
                else:
                    reformulated += "."
        
        return reformulated
    
    def _is_valid_reformulation(self, original: str, reformulated: str) -> bool:
        """验证重构是否有效"""
        # 基本验证
        if not reformulated or len(reformulated.strip()) < 3:
            return False
        
        # 检查是否过于相似（没有实际改进）
        if original.lower().strip() == reformulated.lower().strip():
            return False
        
        # 检查是否包含明显的错误模式
        error_patterns = [
            "I cannot", "I don't", "Sorry", "抱歉", "无法", "不能",
            "I am not", "我不是", "我无法", "Cannot determine", "无法确定"
        ]
        
        for pattern in error_patterns:
            if pattern.lower() in reformulated.lower():
                return False
        
        # 检查是否是垃圾文本或指导性文本
        junk_patterns = [
            r'^[），。、；：！？\s]+$',  # 只有标点符号
            r'保持.*简洁',  # 包含"保持简洁"的指令
            r'确保.*独立',  # 包含"确保独立"的指令
            r'規則|指導|原則',  # 包含指导性词汇（繁体）
            r'只输出|不要解释',  # 包含指令性文本
            r'重构.*指导',  # 包含重构指导
        ]
        
        import re
        for pattern in junk_patterns:
            if re.search(pattern, reformulated):
                return False
        
        # 检查是否包含有意义的实体词汇
        meaningful_entities = [
            # 加密货币 - 简体中文
            '比特币', '以太坊', '区块链', '加密货币', '数字货币', 'DeFi',
            # 加密货币 - 繁体中文
            '比特幣', '以太坊', '區塊鏈', '加密貨幣', '數字貨幣',
            # 英文
            'Bitcoin', 'Ethereum', 'blockchain', 'cryptocurrency', 
            # 钱包相关 - 简体中文
            '冷钱包', '热钱包', '硬件钱包', '纸钱包', '钱包',
            # 钱包相关 - 繁体中文
            '冷錢包', '熱錢包', '硬件錢包', '紙錢包', '錢包',
            # 英文钱包术语
            'cold wallet', 'hot wallet', 'hardware wallet', 'paper wallet', 'wallet',
            # 交易相关 - 简体中文
            '交易所', '挖矿', '矿机', '私钥', '公钥',
            # 交易相关 - 繁体中文
            '交易所', '挖礦', '礦機', '私鑰', '公鑰',
            # 英文交易术语
            'exchange', 'mining', 'miner', 'private key', 'public key'
        ]
        
        # 如果原问题有代词（它、这个、那个、一个），重构后应该包含实体
        pronouns = ['它', '这个', '那个', '一个', '他', 'it', 'this', 'that', 'one', 'he']
        has_pronoun = any(pronoun in original for pronoun in pronouns)
        has_entity = any(entity in reformulated for entity in meaningful_entities)
        
        if has_pronoun and not has_entity:
            return False
        
        # 检查长度是否合理（更严格）
        max_length = max(len(original) * 2, 30)  # 更保守的长度限制
        if len(reformulated) > max_length:
            return False
        
        # 检查是否包含核心问题词汇
        question_indicators = ['什么', '如何', '怎么', '哪', '为什么', 'what', 'how', 'why', 'where', 'when']
        has_question = any(indicator in original.lower() or indicator in reformulated.lower() for indicator in question_indicators)
        
        # 如果原问题是问句，重构后也应该是问句
        if has_question and not (reformulated.endswith('？') or reformulated.endswith('?')):
            return False
        
        return True

# 全局实例
query_reformulation_service = QueryReformulationService()
