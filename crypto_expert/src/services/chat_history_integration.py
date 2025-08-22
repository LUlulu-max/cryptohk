"""
Real-time chat history integration middleware
自动保存对话消息并提供上下文感知功能
"""
from typing import Optional
from src.services.chat_history_manager import chat_history_manager
from src.services.in_memory_chat_history import in_memory_chat_history
from src.models.chat_history import Message, MessageRole
from src.models.schemas import ChatRequest, ChatResponse
from src.utils.logging import get_logger
from datetime import datetime

logger = get_logger(__name__)

class ChatHistoryIntegration:
    """实时聊天历史记录集成类"""
    
    def __init__(self, in_memory_history=None):
        self.chat_history_manager = chat_history_manager
        self.in_memory_history = in_memory_history or in_memory_chat_history
        
    def save_user_message(self, conversation_id: str, user_message: str, user_id: str = "default_user") -> None:
        """保存用户消息到历史记录"""
        try:
            if conversation_id:
                # 保存到内存中（用于快速访问）
                self.in_memory_history.add_message(
                    conversation_id=conversation_id,
                    role="user",
                    content=user_message
                )
                logger.debug(f"Saved user message to in-memory history: {conversation_id}")
                
        except Exception as e:
            logger.error(f"Error saving user message: {e}")
    
    def save_assistant_message(self, conversation_id: str, assistant_response: str, user_id: str = "default_user") -> None:
        """保存助手回复到历史记录"""
        try:
            if conversation_id:
                # 保存到内存中（用于快速访问）
                self.in_memory_history.add_message(
                    conversation_id=conversation_id,
                    role="assistant", 
                    content=assistant_response
                )
                logger.debug(f"Saved assistant message to in-memory history: {conversation_id}")
                
        except Exception as e:
            logger.error(f"Error saving assistant message: {e}")
    
    def get_conversation_context(self, conversation_id: str, limit: int = 10, lang_variant: str = "en") -> str:
        """获取对话上下文用于查询重构"""
        try:
            # 多语言的"无历史记录"消息
            no_history_messages = {
                "en": "No previous conversation history.",
                "zh-hans": "没有之前的对话历史记录。",
                "zh-hant": "沒有之前的對話歷史記錄。"
            }
            no_history_msg = no_history_messages.get(lang_variant, no_history_messages["en"])
            
            if not conversation_id:
                return no_history_msg
            
            # 首先尝试从内存中获取（更快）
            context = self.in_memory_history.format_history_for_context(conversation_id, limit, lang_variant)
            
            # 如果内存中没有，尝试从DynamoDB获取
            if context in ["No previous conversation history.", no_history_msg] and self.chat_history_manager.enabled:
                context = self.chat_history_manager.format_messages_for_context(conversation_id, limit)
            
            # 如果仍然没有历史记录，返回对应语言的消息
            if context == "No previous conversation history.":
                context = no_history_msg
                
            return context
            
        except Exception as e:
            logger.error(f"Error getting conversation context: {e}")
            return "Error retrieving conversation history."
    
    def has_conversation_history(self, conversation_id: str) -> bool:
        """检查是否有对话历史记录"""
        try:
            if not conversation_id:
                return False
                
            # 检查内存中的历史记录
            messages = self.in_memory_history.get_history(conversation_id, limit=1)
            if messages:
                return True
                
            # 检查持久化存储中的历史记录
            if self.chat_history_manager.enabled:
                recent_messages = self.chat_history_manager.get_recent_messages(conversation_id, limit=1)
                return len(recent_messages) > 0
                
            return False
            
        except Exception as e:
            logger.error(f"Error checking conversation history: {e}")
            return False
    
    def needs_query_reformulation(self, query: str, conversation_id: str) -> bool:
        """判断查询是否需要重构（基于引用词和历史记录）"""
        try:
            import re
            
            # 检查是否包含引用性词汇
            reference_words = [
                # 英文引用词
                'it', 'that', 'this', 'them', 'they', 'those', 'these', 'one', 'two', 'some',
                'buy one', 'get one', 'purchase one', 'order one',
                'buy two', 'get two', 'purchase two', 'order two',
                # 简体中文引用词  
                '它', '这个', '那个', '这些', '那些', '他们', '她们', '它们',
                '买一个', '买个', '购买一个', '要一个', '来一个', '可以买', '能买',
                '怎么买', '如何购买', '在哪买', '哪里买', '一个', '两个',
                '买两个', '要两个', '来两个', '购买两个',
                # 繁体中文引用词
                '這個', '那個', '這些', '那些', '他們', '她們', '它們',
                '買一個', '買個', '購買一個', '要一個', '來一個', '可以買', '能買',
                '怎麼買', '如何購買', '在哪買', '哪裡買', '一個', '兩個',
                '買兩個', '要兩個', '來兩個', '購買兩個', '這', '那'
            ]
            
            query_lower = query.lower()
            has_reference = False
            matched_word = None
            
            # 使用更精确的匹配方式
            for word in reference_words:
                if len(word.split()) > 1:  # 多词短语
                    if word in query_lower:
                        has_reference = True
                        matched_word = word
                        break
                else:  # 单词
                    # 对于中文字符，使用直接匹配
                    if any('\u4e00' <= char <= '\u9fff' for char in word):
                        if word in query_lower:
                            has_reference = True
                            matched_word = word
                            break
                    else:
                        # 对于英文单词，使用单词边界匹配
                        if re.search(r'\b' + re.escape(word) + r'\b', query_lower):
                            has_reference = True
                            matched_word = word
                            break
            
            # 如果没有引用词，不需要重构
            if not has_reference:
                logger.debug(f"Query does not need reformulation: '{query}' (no reference words)")
                return False
            
            # 如果有引用词但没有历史记录，也不需要重构
            if not self.has_conversation_history(conversation_id):
                logger.debug(f"Query has reference word '{matched_word}' but no history: '{query}'")
                return False
                
            logger.info(f"Query needs reformulation: '{query}' (has reference word '{matched_word}' and history)")
            return True
            
        except Exception as e:
            logger.error(f"Error checking if query needs reformulation: {e}")
            return False

# 全局实例
chat_history_integration = ChatHistoryIntegration()
