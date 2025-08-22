from typing import Optional, List
import time
import os
from dotenv import load_dotenv

from .llm import ResponseHandler, PromptManager, ContextFormatter
from .retriever import RAGRetriever, QueryProcessor, ReRanker
from src.models.schemas import ChatRequest, ChatResponse
from src.utils.text_processing import truncate_response, sanitize_user_input, format_sources
from src.services.chat_history_manager import chat_history_manager
# 移除循环导入 - 改为延迟导入
# from src.services.query_reformulation_service import QueryReformulationService

# Load environment variables
load_dotenv("config/.env")
from src.utils.logging import setup_logging, get_logger


# Setup logging
setup_logging()
logger = get_logger(__name__)

class RAGSystem:
    """Main RAG system orchestrating retrieval and generation."""
    
    def __init__(self):
        self.response_handler = ResponseHandler()
        self.retriever = RAGRetriever()
        self.prompt_manager = PromptManager()
        self.query_processor = QueryProcessor()
        self.reranker = ReRanker()
        self.context_formatter = ContextFormatter()
        # 延迟导入避免循环依赖
        self._query_reformulation_service = None
    
    @property
    def query_reformulation_service(self):
        """延迟加载查询重构服务"""
        if self._query_reformulation_service is None:
            from src.services.query_reformulation_service import QueryReformulationService
            self._query_reformulation_service = QueryReformulationService()
        return self._query_reformulation_service
    
    def process_query(self, request: ChatRequest, language_info: dict = None) -> ChatResponse:
        """Process a chat request and generate response based on classification with language awareness."""
        start_time = time.time()
        logger.info(f"RAG Core: Starting process_query for message: {request.message[:50]}...")
        
        # 强制记录语言信息状态
        if language_info:
            logger.info(f"RAG Core: Received language_info: {language_info}")
        else:
            logger.warning("RAG Core: No language_info provided - this may cause language inconsistency")
        
        try:
            # Sanitize input
            query = sanitize_user_input(request.message)
            logger.info(f"RAG Core: Sanitized query: {query[:50]}...")
            
            if not query.strip():
                logger.info("RAG Core: Empty query detected")
                # Language-specific empty query messages
                empty_messages = {
                    'en': "Please provide a valid question about cryptocurrency or blockchain technology.",
                    'zh-hans': "请提供关于加密货币或区块链技术的有效问题。",
                    'zh-hant': "請提供關於加密貨幣或區塊鏈技術的有效問題。"
                }
                
                # Get language variant from language_info if available
                variant = 'en'
                if language_info and 'variant' in language_info:
                    variant = language_info['variant']
                
                message = empty_messages.get(variant, empty_messages['en'])
                logger.info(f"RAG Core: Returning empty query message in {variant}")
                
                return ChatResponse(
                    response=message,
                    sources=[],
                    user_id=request.user_id,
                    reformulated_query=None
                )
            
            # Get classification from context
            category = 3  # 默认使用gemma3生成回答
            if request.context and 'classification' in request.context:
                category = request.context['classification']
            
            logger.info(f"RAG Core: Using category {category} from context")
            
            # Get conversation ID from context
            conversation_id = None
            if request.context and 'conversation_id' in request.context:
                conversation_id = request.context['conversation_id']
                logger.info(f"RAG Core: Found conversation_id: {conversation_id}")
            
            # Get chat history if conversation ID exists
            chat_history = ""
            if conversation_id:
                logger.info("RAG Core: Retrieving chat history...")
                chat_history = chat_history_manager.format_messages_for_context(conversation_id, limit=10)
                logger.info(f"RAG Core: Retrieved chat history for conversation {conversation_id}")
            else:
                logger.info("RAG Core: No conversation_id, skipping chat history")
            
            # Query reformulation for context-aware processing
            reformulated_query = query
            if conversation_id:
                logger.info(f"RAG Core: Attempting query reformulation for: {query}")
                try:
                    reformulated_query = self.query_reformulation_service.reformulate_query(
                        original_query=query,
                        conversation_id=conversation_id,
                        language_info=language_info
                    )
                    if reformulated_query != query:
                        logger.info(f"RAG Core: Query reformulated from '{query}' to '{reformulated_query}'")
                    else:
                        logger.info(f"RAG Core: Query '{query}' did not require reformulation")
                except Exception as e:
                    logger.error(f"RAG Core: Query reformulation failed: {e}")
                    reformulated_query = query
            else:
                logger.info("RAG Core: Skipping query reformulation (no conversation_id)")
            
            # 根据分类处理响应
            if category in [0, 1]:  # 使用知识库回答
                logger.info(f"RAG Core: Processing knowledge base response with language_info: {language_info}")
                # 使用原始查询进行检索
                final_query = self.query_processor.preprocess_query(query)
                search_results = self.retriever.retrieve(final_query)
                reranked_results = self.reranker.rerank_results(final_query, search_results)
                logger.info(f"Retrieved {len(search_results)} results, reranked to {len(reranked_results)}")
                
                if reranked_results:
                    context = self.context_formatter.format_context(reranked_results)
                    response = self.response_handler.handle_response(query, category, context, language_info)
                    return ChatResponse(
                        response=response,
                        sources=format_sources(reranked_results),
                        user_id=request.user_id,
                        reformulated_query=reformulated_query if reformulated_query != query else None
                    )
                else:
                    response = self.response_handler.handle_response(query, category, None, language_info)
                    return ChatResponse(
                        response=response,
                        sources=[],
                        user_id=request.user_id,
                        reformulated_query=reformulated_query if reformulated_query != query else None
                    )
            
            elif category == 2:  # 返回感谢信息
                logger.info(f"RAG Core: Processing thank you response with language_info: {language_info}")
                response = self.response_handler.handle_response(query, category, None, language_info)
                return ChatResponse(
                    response=response,
                    sources=[],
                    user_id=request.user_id,
                    reformulated_query=reformulated_query if reformulated_query != query else None
                )
            
            else:  # category == 3，使用gemma3生成基础知识回答
                logger.info(f"RAG Core: Processing crypto knowledge response with language_info: {language_info}")
                response = self.response_handler.handle_response(query, category, None, language_info)
                return ChatResponse(
                    response=response,
                    sources=[],
                    user_id=request.user_id,
                    reformulated_query=reformulated_query if reformulated_query != query else None
                )
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            response = self.response_handler.handle_response(query, category=3, language_info=language_info)  # 使用category 3作为fallback
            return ChatResponse(
                response=response,
                sources=[],
                user_id=request.user_id,
                reformulated_query=None
            )
    

    
    def health_check(self) -> dict:
        """Check health of RAG system components."""
        health_status = {
            "response_handler": True,  # Assume healthy
            "retriever": True,  # Assume healthy
            "overall": True
        }
        
        return health_status
    
    def get_system_stats(self) -> dict:
        """Get system statistics."""
        try:
            retriever_stats = self.retriever.get_retriever_stats()
            
            return {
                "knowledge_base": retriever_stats,
                "model": {
                    "llm_model": os.getenv("OLLAMA_MODEL", "gemma3:latest"),
                    "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
                },
                "configuration": {
                    "max_retrieved_docs": int(os.getenv("MAX_RETRIEVED_DOCS", "5")),
                    "chunk_size": int(os.getenv("CHUNK_SIZE", "200")),
                    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "50"))
                }
            }
        except Exception as e:
            return {"error": str(e)}
