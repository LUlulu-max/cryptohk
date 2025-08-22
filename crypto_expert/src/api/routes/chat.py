from fastapi import APIRouter, HTTPException, Depends, status, Request, BackgroundTasks
from typing import Dict, Any

from ..auth import limiter, RateLimitConfig
from src.models.schemas import ChatRequest, ChatResponse
from src.rag.core import RAGSystem
from src.services.chat_history_manager import chat_history_manager
from src.services.question_handler import QuestionHandler
from src.services.chat_history_integration import chat_history_integration
from src.services.query_reformulation_service import query_reformulation_service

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
    """Main chat endpoint with integrated classification workflow and context-aware processing."""
    try:
        # Fix encoding issues in the message before processing
        original_message = chat_request.message
        
        # Add comprehensive encoding debugging
        print(f"DEBUG: Received message: '{original_message}'")
        print(f"DEBUG: Message length: {len(original_message)}")
        print(f"DEBUG: Message bytes: {original_message.encode('utf-8', errors='replace')}")
        print(f"DEBUG: Message char codes: {[ord(c) for c in original_message]}")
        
        # Check for encoding corruption (question marks or replacement characters)
        if '?' in original_message and len(original_message) < 20:
            # Log potential encoding issue
            print(f"DEBUG: Potential encoding issue detected in message: {original_message}")
            print(f"DEBUG: Message char codes: {[ord(c) for c in original_message]}")
        
        # Check for replacement characters
        if '�' in original_message:
            print(f"DEBUG: Replacement characters detected in message: {original_message}")
        
        # Set user context (using a default user ID since auth is removed)
        chat_request.user_id = "default_user"
        
        # Extract conversation_id from multiple sources
        conversation_id = None
        # First check if it's provided directly in the request
        if chat_request.conversation_id:
            conversation_id = chat_request.conversation_id
        # Fallback to context if available
        elif chat_request.context and 'conversation_id' in chat_request.context:
            conversation_id = chat_request.context['conversation_id']
        
        # If no conversation_id is provided, generate a new one for new conversations
        if not conversation_id:
            import uuid
            conversation_id = str(uuid.uuid4())
            print(f"🆕 Generated new conversation_id: {conversation_id}")
        
        # Store it in the request for the RAG system
        chat_request.conversation_id = conversation_id
        
        # Save user message to history BEFORE processing (always save for any conversation)
        chat_history_integration.save_user_message(
            conversation_id=conversation_id,
            user_message=original_message,
            user_id=chat_request.user_id
        )
        
        # Check if query needs reformulation based on context
        reformulated_query = None
        print(f"🔍 DEBUG: Checking reformulation for: '{original_message}', conversation_id: {conversation_id}")
        
        if conversation_id and chat_history_integration.needs_query_reformulation(original_message, conversation_id):
            print(f"✅ DEBUG: Query NEEDS reformulation")
            # Get language info for reformulation (will be determined during classification)
            # For now, do a simple language detection
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in original_message)
            if has_chinese:
                # Simple Chinese variant detection
                simplified_chars = ['什么', '比特币', '货币', '问题', '个', '买']
                has_simplified = any(char in original_message for char in simplified_chars)
                language_info = {
                    "variant": "zh-hans" if has_simplified else "zh-hant",
                    "language_code": "zh"
                }
            else:
                language_info = {"variant": "en", "language_code": "en"}
            
            print(f"🌐 DEBUG: Language info: {language_info}")
            
            reformulated_query = query_reformulation_service.reformulate_query(
                original_query=original_message,
                conversation_id=conversation_id,
                language_info=language_info
            )
            
            print(f"🔄 DEBUG: Reformulation result: '{reformulated_query}'")
            
            # Use reformulated query for processing if it's different
            if reformulated_query != original_message:
                chat_request.message = reformulated_query
                print(f"🔄 Query reformulated: '{original_message}' -> '{reformulated_query}'")
            else:
                print(f"⚠️ DEBUG: No change in reformulation")
                reformulated_query = None  # No reformulation occurred
        else:
            if not conversation_id:
                print(f"❌ DEBUG: No conversation_id provided")
            else:
                print(f"❌ DEBUG: Query does NOT need reformulation")
            reformulated_query = None  # No reformulation occurred
        
        # Process query through classification workflow
        # Note: chat_request.message now contains the query to be classified (original or reformulated)
        response = get_question_handler().process_question(chat_request, conversation_id, reformulated_query)
        
        # Note: conversation_id and reformulated_query are now passed directly to process_question
        # and handled in the QuestionHandler, so no need to set them afterward
        
        # Save assistant response to history AFTER processing (always save for any conversation)
        chat_history_integration.save_assistant_message(
            conversation_id=conversation_id,
            assistant_response=response.response,
            user_id=chat_request.user_id
        )
        
        # Handle SET_C (ignored) questions - return empty response for frontend
        if response.response_type == "ignored":
            # Still log the interaction but return minimal response
            return ChatResponse(
                response="",
                sources=[],
                confidence=response.confidence,
                user_id=response.user_id,
                conversation_id=response.conversation_id,  # Use from response
                classification=response.classification,
                response_type="ignored",
                reformulated_query=response.reformulated_query  # Use from response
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
                    "stage_1": "BERT A - Question type classification (0/1/2/3)",
                    "stage_2a": "BERT B - Specific question identification for SET_A (0-25) and SET_B (26-29)",
                    "stage_2b": "Standard answers lookup for both SET_A and SET_B",
                    "stage_2c": "Thank you message for SET_C",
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
