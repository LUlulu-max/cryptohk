from fastapi import APIRouter, HTTPException, Depends, status, Request, BackgroundTasks
from typing import Dict, Any

from ..auth import limiter, RateLimitConfig
from src.models.schemas import ChatRequest, ChatResponse
from src.rag.core import RAGSystem
from src.services.chat_history_manager import chat_history_manager
from src.services.question_handler import QuestionHandler

# Initialize RAG system and question handler
_rag_system = None
_question_handler = None

def get_rag_system() -> RAGSystem:
    global _rag_system
    if _rag_system is None:
        _rag_system = RAGSystem()
    return _rag_system

def get_question_handler() -> QuestionHandler:
    global _question_handler
    if _question_handler is None:
        _question_handler = QuestionHandler(rag_system=get_rag_system())
    return _question_handler

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
@limiter.limit(RateLimitConfig.get_rate_limit())
async def chat_endpoint(
    request: Request,
    chat_request: ChatRequest
):
    """Main chat endpoint with integrated classification workflow."""
    try:
        # Set user context (using a default user ID since auth is removed)
        chat_request.user_id = "default_user"
        
        # Extract conversation_id from context if available
        conversation_id = None
        if chat_request.context and 'conversation_id' in chat_request.context:
            conversation_id = chat_request.context['conversation_id']
            # Store it in the request for the RAG system
            chat_request.conversation_id = conversation_id
        
        # Process query through classification workflow
        response = get_question_handler().process_question(chat_request)
        
        # Handle SET_C (ignored) questions - return empty response for frontend
        if response.response_type == "ignored":
            # Still log the interaction but return minimal response
            return ChatResponse(
                response="",
                sources=[],
                confidence=response.confidence,
                user_id=response.user_id,
                classification=response.classification,
                response_type="ignored"
            )
        
        return response
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat request: {str(e)}"
        )


@router.get("/chat/history/{conversation_id}")
async def get_chat_history(conversation_id: str) -> Dict[str, Any]:
    """Get chat history for a specific conversation."""
    try:
        conversation = chat_history_manager.get_conversation(conversation_id)
        
        if not conversation:
            return {
                "conversation_id": conversation_id,
                "messages": [],
                "total_messages": 0,
                "message": "No conversation found"
            }
        
        return {
            "conversation_id": conversation_id,
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat(),
                    "reformulated_content": getattr(msg, 'reformulated_content', None)
                }
                for msg in conversation.messages
            ],
            "total_messages": len(conversation.messages),
            "created_at": conversation.created_at.isoformat(),
            "ended_at": conversation.ended_at.isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving chat history: {str(e)}"
        )


@router.get("/chat/classification/info")
async def get_classification_info() -> Dict[str, Any]:
    """Get information about the classification service."""
    try:
        classification_info = get_question_handler().get_classification_info()
        
        return {
            "classification_workflow": {
                "enabled": True,
                "stages": {
                    "stage_1": "BERT A - Question type classification (A/B/C/D)",
                    "stage_2a": "BERT B - Specific question identification for SET_A",
                    "stage_2b": "Fixed message for SET_B",
                    "stage_2c": "Silent processing for SET_C",
                    "stage_2d": "RAG + LLM for SET_D"
                }
            },
            "services": classification_info
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving classification info: {str(e)}"
        )


@router.get("/chat/stats")
async def get_chat_stats() -> Dict[str, Any]:
    """Get chat system statistics."""
    try:
        rag_stats = get_rag_system().get_system_stats()
        classification_info = get_question_handler().get_classification_info()
        
        return {
            "rag_system": rag_stats,
            "classification_system": classification_info,
            "chat_history": {
                "enabled": chat_history_manager.enabled,
                "service": "DynamoDB" if chat_history_manager.enabled else "Disabled"
            }
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving stats: {str(e)}"
        )


@router.get("/chat/health")
async def check_chat_health() -> Dict[str, Any]:
    """Check health of chat system components."""
    try:
        health = get_rag_system().health_check()
        
        status_code = status.HTTP_200_OK if health.get("overall") else status.HTTP_503_SERVICE_UNAVAILABLE
        
        return {
            "status": "healthy" if health.get("overall") else "unhealthy",
            "components": health
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Health check failed: {str(e)}"
        )
