from datetime import datetime
from typing import Optional
import os
from dotenv import load_dotenv

from src.models.chat_history import Conversation, SaveConversationRequest
from src.services.dynamodb_service import dynamodb_service
from src.utils.logging import get_logger

# Load environment variables
load_dotenv("config/.env")

logger = get_logger(__name__)


class ChatHistoryManager:
    """Simple manager for storing conversations."""
    
    def __init__(self):
        """Initialize chat history manager."""
        try:
            self.dynamodb_service = dynamodb_service
        except Exception as e:
            logger.warning(f"Failed to initialize DynamoDB service: {e}")
            self.dynamodb_service = None
    
    def save_conversation(self, request: SaveConversationRequest) -> bool:
        """Save a complete conversation to DynamoDB."""
        if not self.dynamodb_service:
            logger.warning("DynamoDB service not available - cannot save conversation")
            return False
        
        try:
            # Create conversation object
            conversation = Conversation(
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                messages=request.messages,
                created_at=request.messages[0].timestamp if request.messages else datetime.utcnow(),
                ended_at=request.messages[-1].timestamp if request.messages else datetime.utcnow(),
                metadata=request.metadata
            )
            
            # Save to DynamoDB
            success = self.dynamodb_service.save_conversation(conversation)
            
            if success:
                logger.info(f"Saved conversation {request.conversation_id} with {len(request.messages)} messages")
            else:
                logger.error(f"Failed to save conversation {request.conversation_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error saving conversation: {e}")
            return False
    
    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Get a conversation by ID (optional, for future use)."""
        if not self.dynamodb_service:
            return None
        
        try:
            return self.dynamodb_service.get_conversation(conversation_id)
        except Exception as e:
            logger.error(f"Error retrieving conversation {conversation_id}: {e}")
            return None
    
    def get_recent_messages(self, conversation_id: str, limit: int = 10) -> list:
        """Get recent messages from a conversation for context."""
        if not self.dynamodb_service:
            return []
        
        try:
            conversation = self.get_conversation(conversation_id)
            if not conversation or not conversation.messages:
                return []
            
            # Return the last 'limit' messages
            recent_messages = conversation.messages[-limit:] if len(conversation.messages) > limit else conversation.messages
            return recent_messages
            
        except Exception as e:
            logger.error(f"Error retrieving recent messages for conversation {conversation_id}: {e}")
            return []
    
    def format_messages_for_context(self, conversation_id: str, limit: int = 10) -> str:
        """Format recent messages as context string for query reformulation."""
        try:
            messages = self.get_recent_messages(conversation_id, limit)
            
            if not messages:
                return "No previous conversation history."
            
            formatted_lines = []
            for message in messages:
                role_label = "User" if message.role == "user" else "Assistant"
                # Truncate very long messages for context
                # content = message.content[:500] + "..." if len(message.content) > 500 else message.content
                content = message.content 
                formatted_lines.append(f"{role_label}: {content}")
            
            return "\n".join(formatted_lines)
            
        except Exception as e:
            logger.error(f"Error formatting messages for conversation {conversation_id}: {e}")
            return "Error retrieving conversation history."
    
    @property
    def enabled(self) -> bool:
        """Check if the chat history manager is enabled."""
        return self.dynamodb_service is not None and os.getenv("USE_DYNAMODB", "true").lower() == "true"
    
    def health_check(self) -> bool:
        """Check if chat history service is healthy."""
        if not self.enabled:
            return True  # Disabled service is considered "healthy"
        
        return self.dynamodb_service.health_check()


# Global instance
chat_history_manager = ChatHistoryManager()
