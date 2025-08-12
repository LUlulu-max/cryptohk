from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
from enum import Enum


class MessageRole(str, Enum):
    """Message role in conversation."""
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    """Simple message model."""
    role: MessageRole = Field(..., description="Message role (user/assistant)")
    content: str = Field(..., description="Message content")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Message timestamp")
    reformulated_content: Optional[str] = Field(default=None, description="Reformulated/standardized version of user query (only for user messages)")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class Conversation(BaseModel):
    """Complete conversation model for storage."""
    conversation_id: str = Field(..., description="Unique conversation identifier")
    user_id: Optional[str] = Field(default=None, description="User identifier (optional)")
    messages: List[Message] = Field(..., description="List of messages in conversation")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Conversation start time")
    ended_at: datetime = Field(default_factory=datetime.utcnow, description="Conversation end time")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional conversation metadata")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class SaveConversationRequest(BaseModel):
    """Request to save a conversation."""
    conversation_id: str = Field(..., description="Conversation identifier")
    user_id: Optional[str] = Field(default=None, description="User identifier (optional)")
    messages: List[Message] = Field(..., description="List of messages")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")


class SaveConversationResponse(BaseModel):
    """Response for saving a conversation."""
    success: bool = Field(..., description="Whether save was successful")
    conversation_id: str = Field(..., description="Conversation identifier")
    message_count: int = Field(..., description="Number of messages saved")
    message: str = Field(..., description="Status message")
