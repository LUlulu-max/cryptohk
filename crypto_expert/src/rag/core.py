from typing import Optional, List
import time
import os
from dotenv import load_dotenv

from .llm import OllamaLLM, PromptManager, ContextFormatter
from .retriever import RAGRetriever, QueryProcessor, ReRanker
from src.models.schemas import ChatRequest, ChatResponse
from src.utils.text_processing import truncate_response, sanitize_user_input, format_sources
from src.services.chat_history_manager import chat_history_manager

# Load environment variables
load_dotenv("config/.env")
from src.utils.logging import setup_logging, get_logger


# Setup logging
setup_logging()
logger = get_logger(__name__)

class RAGSystem:
    """Main RAG system orchestrating retrieval and generation."""
    
    def __init__(self):
        self.llm = OllamaLLM()
        self.retriever = RAGRetriever()
        self.prompt_manager = PromptManager()
        self.query_processor = QueryProcessor()
        self.reranker = ReRanker()
        self.context_formatter = ContextFormatter()
    
    def process_query(self, request: ChatRequest) -> ChatResponse:
        """Process a chat request and generate response."""
        start_time = time.time()
        
        try:
            # Sanitize input
            query = sanitize_user_input(request.message)
            
            if not query.strip():
                return ChatResponse(
                    response="Please provide a valid question about cryptocurrency or blockchain technology.",
                    sources=[],
                    user_id=request.user_id
                )
            
            # Get conversation ID from context or generate one
            conversation_id = None
            if request.context and 'conversation_id' in request.context:
                conversation_id = request.context['conversation_id']
            
            # Get chat history if conversation ID exists
            chat_history = ""
            if conversation_id:
                chat_history = chat_history_manager.format_messages_for_context(conversation_id, limit=10)
                logger.info(f"Retrieved chat history for conversation {conversation_id}")
            
            # Use the raw query without reformulation
            final_query = self.query_processor.preprocess_query(query)
            
            # Retrieve relevant documents
            search_results = self.retriever.retrieve(final_query)
            
            # Re-rank results
            reranked_results = self.reranker.rerank_results(final_query, search_results)
            logger.info(f"Retrieved {len(search_results)} results, reranked to {len(reranked_results)}")
            # Generate response
            if reranked_results:
                response_text = self._generate_response_with_context(query, reranked_results, chat_history)
                sources = self.context_formatter.extract_sources(reranked_results)
                confidence = self._calculate_confidence(reranked_results)
                logger.info(f'source: {sources}, confidence: {confidence}')
            else:
                response_text = self._generate_fallback_response(query, chat_history)
                sources = []
                confidence = 0.1
            
            # Store conversation history if conversation ID exists
            if conversation_id and chat_history_manager.enabled:
                pass
            
            response = ChatResponse(
                response=response_text,
                sources=format_sources(sources),
                confidence=confidence,
                user_id=request.user_id
            )
            return response
            
        except Exception as e:
            print(f"Error processing query: {e}")
            return ChatResponse(
                response=os.getenv("FALLBACK_RESPONSE", "I don't have specific information about that topic in my knowledge base. Could you please rephrase your question or ask about cryptocurrency basics, blockchain technology, or DeFi protocols?"),
                sources=[],
                confidence=0.0,
                user_id=request.user_id
            )
    
    def _generate_response_with_context(self, query: str, search_results: List[dict], chat_history: str = "") -> str:
        """Generate response using retrieved context and chat history."""
        context = self.context_formatter.format_context(search_results)
        prompt = self.prompt_manager.get_crypto_expert_prompt(context, query, chat_history)
        
        response = self.llm.generate_response(prompt)
        
        # Validate response quality
        if len(response.strip()) < 50:  # Too short response
            return self._generate_fallback_response(query, chat_history)
        
        return response
    
    def _generate_fallback_response(self, query: str, chat_history: str = "") -> str:
        """Generate fallback response when no context is available."""
        # Use the LLM's general knowledge with a fallback prompt
        prompt = self.prompt_manager.get_fallback_prompt(query, chat_history)
        response = self.llm.generate_response(prompt)
        
        if len(response.strip()) < 30:
            return os.getenv("FALLBACK_RESPONSE", "I don't have specific information about that topic in my knowledge base. Could you please rephrase your question or ask about cryptocurrency basics, blockchain technology, or DeFi protocols?")
        return response
    
    def _calculate_confidence(self, search_results: List[dict]) -> float:
        """Calculate confidence score based on retrieval results."""
        if not search_results:
            return 0.0
        
        # Average of top scores
        scores = [result.get("score", 0) for result in search_results[:3]]
        avg_score = sum(scores) / len(scores)
        
        # Adjust based on number of results
        num_results_factor = min(len(search_results) / 3, 1.0)
        
        confidence = avg_score * num_results_factor
        return min(confidence, 0.95)  # Cap confidence
    
    def health_check(self) -> dict:
        """Check health of RAG system components."""
        health_status = {
            "llm": False,
            "retriever": False,
            "overall": False
        }
        
        try:
            # Check LLM
            logger.info("Checking LLM health")
            health_status["llm"] = self.llm.check_health()
            logger.info(f"LLM health status: {health_status['llm']}")
            # Check retriever/vector store
            stats = self.retriever.get_retriever_stats()
            logger.info(f"Retriever stats: {stats}")
            health_status["retriever"] = "error" not in stats
            
            # Overall health
            health_status["overall"] = all([
                health_status["llm"],
                health_status["retriever"]
            ])
            
        except Exception as e:
            print(f"Health check error: {e}")
        
        return health_status
    
    def get_system_stats(self) -> dict:
        """Get system statistics."""
        try:
            retriever_stats = self.retriever.get_retriever_stats()
            
            return {
                "knowledge_base": retriever_stats,
                "model": {
                    "llm_model": os.getenv("OLLAMA_MODEL", "gemma3:latest"),
                    "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
                },
                "configuration": {
                    "max_retrieved_docs": int(os.getenv("MAX_RETRIEVED_DOCS", "5")),
                    "chunk_size": int(os.getenv("CHUNK_SIZE", "200")),
                    "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "50"))
                }
            }
        except Exception as e:
            return {"error": str(e)}
