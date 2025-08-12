from fastapi import APIRouter, HTTPException, Depends, Request
from typing import Optional

from ..auth import limiter
from src.models.chat_history import SaveConversationRequest, SaveConversationResponse
from src.services.chat_history_manager import chat_history_manager
from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/conversations", tags=["conversations"])


@router.post("/save", response_model=SaveConversationResponse)
@limiter.limit("20/minute")
async def save_conversation(
    request: Request,
    conversation_request: SaveConversationRequest
):
    """Save a complete conversation to the database."""
    try:
        # Check if chat history manager is available
        if not hasattr(chat_history_manager, 'dynamodb_service') or chat_history_manager.dynamodb_service is None:
            raise HTTPException(
                status_code=503,
                detail="DynamoDB service is not available"
            )
            
        success = chat_history_manager.save_conversation(conversation_request)
        
        if success:
            return SaveConversationResponse(
                success=True,
                conversation_id=conversation_request.conversation_id,
                message_count=len(conversation_request.messages),
                message="Conversation saved successfully"
            )
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to save conversation"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error saving conversation {conversation_request.conversation_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save conversation: {str(e)}"
        )


@router.get("/health")
async def conversation_storage_health():
    """Check conversation storage service health."""
    try:
        is_healthy = chat_history_manager.health_check()
        
        return {
            "service": "conversation-storage",
            "status": "healthy" if is_healthy else "unhealthy",
            "enabled": chat_history_manager.enabled,
            "dynamodb_available": chat_history_manager.dynamodb_service is not None
        }
        
    except Exception as e:
        logger.error(f"Conversation storage health check failed: {e}")
        return {
            "service": "conversation-storage",
            "status": "unhealthy",
            "error": str(e),
            "enabled": chat_history_manager.enabled
        }
