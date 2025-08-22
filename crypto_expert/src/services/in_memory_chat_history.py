from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import json
from collections import defaultdict, deque
from src.models.schemas import ChatMessage
from src.utils.logging import get_logger

logger = get_logger(__name__)


class InMemoryChatHistoryManager:
    """In-memory chat history manager for storing conversation context."""
    
    def __init__(self, max_history_per_conversation: int = 10, max_age_hours: int = 24):
        """
        Initialize the chat history manager.
        
        Args:
            max_history_per_conversation: Maximum number of messages to keep per conversation
            max_age_hours: Maximum age of messages in hours before cleanup
        """
        self.max_history = max_history_per_conversation
        self.max_age = timedelta(hours=max_age_hours)
        # Use deque for efficient append/popleft operations
        self.conversations: Dict[str, deque] = defaultdict(lambda: deque(maxlen=self.max_history))
        self.last_cleanup = datetime.utcnow()
    
    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        """
        Add a message to the conversation history.
        
        Args:
            conversation_id: Unique identifier for the conversation
            role: Either 'user' or 'assistant'
            content: The message content
        """
        try:
            message = ChatMessage(
                role=role,
                content=content,
                timestamp=datetime.utcnow()
            )
            
            self.conversations[conversation_id].append(message)
            logger.debug(f"Added {role} message to conversation {conversation_id}")
            
            # Periodic cleanup
            if datetime.utcnow() - self.last_cleanup > timedelta(hours=1):
                self._cleanup_old_messages()
                
        except Exception as e:
            logger.error(f"Error adding message to conversation {conversation_id}: {e}")
    
    def get_history(self, conversation_id: str, limit: Optional[int] = None) -> List[ChatMessage]:
        """
        Get conversation history for a given conversation ID.
        
        Args:
            conversation_id: Unique identifier for the conversation
            limit: Maximum number of recent messages to return (default: all available)
            
        Returns:
            List of ChatMessage objects in chronological order
        """
        try:
            messages = list(self.conversations.get(conversation_id, []))
            
            if limit and limit > 0:
                messages = messages[-limit:]
            
            return messages
            
        except Exception as e:
            logger.error(f"Error retrieving history for conversation {conversation_id}: {e}")
            return []
    
    def format_history_for_context(self, conversation_id: str, limit: int = 10, lang_variant: str = "en") -> str:
        """
        Format conversation history as a string for use in prompts.
        
        Args:
            conversation_id: Unique identifier for the conversation
            limit: Maximum number of recent messages to include
            lang_variant: Language variant for the "no history" message
            
        Returns:
            Formatted string of conversation history
        """
        try:
            messages = self.get_history(conversation_id, limit)
            
            if not messages:
                # 多语言的"无历史记录"消息
                no_history_messages = {
                    "en": "No previous conversation history.",
                    "zh-hans": "没有之前的对话历史记录。",
                    "zh-hant": "沒有之前的對話歷史記錄。"
                }
                return no_history_messages.get(lang_variant, no_history_messages["en"])
            
            formatted_lines = []
            for message in messages:
                # 根据语言变体设置角色标签
                if lang_variant == "zh-hans":
                    role_label = "用户" if message.role == "user" else "助手"
                elif lang_variant == "zh-hant":
                    role_label = "用戶" if message.role == "user" else "助手"
                else:  # English
                    role_label = "User" if message.role == "user" else "Assistant"
                
                # Truncate very long messages for context
                content = message.content[:500] + "..." if len(message.content) > 500 else message.content
                formatted_lines.append(f"{role_label}: {content}")
            
            return "\n".join(formatted_lines)
            
        except Exception as e:
            logger.error(f"Error formatting history for conversation {conversation_id}: {e}")
            if lang_variant == "zh-hans":
                return "检索对话历史时出错。"
            elif lang_variant == "zh-hant":
                return "檢索對話歷史時出錯。"
            else:
                return "Error retrieving conversation history."
    
    def clear_conversation(self, conversation_id: str) -> bool:
        """
        Clear all history for a specific conversation.
        
        Args:
            conversation_id: Unique identifier for the conversation
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if conversation_id in self.conversations:
                del self.conversations[conversation_id]
                logger.info(f"Cleared conversation history for {conversation_id}")
                return True
            return True  # Already doesn't exist
            
        except Exception as e:
            logger.error(f"Error clearing conversation {conversation_id}: {e}")
            return False
    
    def get_conversation_stats(self) -> Dict[str, Any]:
        """Get statistics about stored conversations."""
        try:
            total_conversations = len(self.conversations)
            total_messages = sum(len(conv) for conv in self.conversations.values())
            
            # Find oldest and newest messages
            all_timestamps = []
            for conv in self.conversations.values():
                all_timestamps.extend([msg.timestamp for msg in conv])
            
            oldest = min(all_timestamps) if all_timestamps else None
            newest = max(all_timestamps) if all_timestamps else None
            
            return {
                "total_conversations": total_conversations,
                "total_messages": total_messages,
                "oldest_message": oldest.isoformat() if oldest else None,
                "newest_message": newest.isoformat() if newest else None,
                "max_history_per_conversation": self.max_history,
                "max_age_hours": self.max_age.total_seconds() / 3600
            }
            
        except Exception as e:
            logger.error(f"Error getting conversation stats: {e}")
            return {"error": str(e)}
    
    def _cleanup_old_messages(self) -> None:
        """Remove old messages based on max_age."""
        try:
            cutoff_time = datetime.utcnow() - self.max_age
            conversations_to_remove = []
            
            for conv_id, messages in self.conversations.items():
                # Filter out old messages
                filtered_messages = deque(
                    [msg for msg in messages if msg.timestamp > cutoff_time],
                    maxlen=self.max_history
                )
                
                if filtered_messages:
                    self.conversations[conv_id] = filtered_messages
                else:
                    conversations_to_remove.append(conv_id)
            
            # Remove empty conversations
            for conv_id in conversations_to_remove:
                del self.conversations[conv_id]
            
            self.last_cleanup = datetime.utcnow()
            
            if conversations_to_remove:
                logger.info(f"Cleaned up {len(conversations_to_remove)} old conversations")
                
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")


# Global instance
in_memory_chat_history = InMemoryChatHistoryManager()
