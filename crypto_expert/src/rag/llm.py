from typing import List, Dict, Any, Optional
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document as LangChainDocument
import time
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")
from src.utils.logging import setup_logging, get_logger


# Setup logging
setup_logging()
logger = get_logger(__name__)

class OllamaLLM:
    """Wrapper for Ollama LLM."""
    
    def __init__(self):
        self.llm = None
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize Ollama LLM."""
        try:
            self.llm = Ollama(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
                model=os.getenv("OLLAMA_MODEL", "gemma3:latest"),
                temperature=0.1,  # Low temperature for factual responses
                top_p=0.9,
                top_k=40,
                repeat_penalty=1.1,
                num_predict=256  # Cap the number of generated tokens at 64
            )
            print(f"Initialized Ollama with model: {os.getenv('OLLAMA_MODEL', 'gemma3:latest')}")
        except Exception as e:
            print(f"Error initializing Ollama: {e}")
            raise
    
    def generate_response(self, prompt: str) -> str:
        """Generate response from Ollama."""
        
        try:
            response = self.llm.invoke(prompt)
            
            
            return response.strip()
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return os.getenv("FALLBACK_RESPONSE", "I don't have specific information about that topic in my knowledge base. Could you please rephrase your question or ask about cryptocurrency basics, blockchain technology, or DeFi protocols?")
    
    def check_health(self) -> bool:
        """Check if Ollama is healthy."""
        try:
            test_response = self.llm.invoke("what is the capital of germany?")
            logger.info(f"Ollama health check response: {test_response}")
            return bool(test_response)
        except:
            return False


class PromptManager:
    """Manage prompts for different scenarios."""
    
    def __init__(self):
        self.query_reformulation_template = PromptTemplate(
            input_variables=["chat_history", "current_question"],
            template="""You are a query reformulation expert. Your task is to reformulate the current user question based on the chat history to make it self-contained and clear.

Chat History (last 10 messages):
{chat_history}

Current User Question: {current_question}

Instructions:
1. If the current question references previous context (like "it", "that", "this", "them", etc.), replace those references with specific terms from the chat history
2. If the question is a follow-up, incorporate relevant context to make it standalone
3. If the question is already clear and self-contained, return it as-is
4. Keep the reformulated question concise but complete
5. Maintain the user's intent and tone

Reformulated Question:"""
        )
        
        self.crypto_expert_template = PromptTemplate(
            input_variables=["context", "question", "chat_history"],
            template="""You are the premier cryptocurrency expert representing Crypto HK. You must provide a CONCISE response that fits within 64 tokens. Be direct and prioritize the most important information.

Context from knowledge base:
{context}

Previous conversation (if any):
{chat_history}

Current question: {question}

Guidelines:
1. Be extremely concise but maintain expertise
2. Focus on one key insight or action
3. Skip standard introductions
4. Omit unnecessary formatting
5. Consider conversation context if relevant

Expert Response:"""
        )
        
        self.fallback_template = PromptTemplate(
            input_variables=["question", "chat_history"],
            template="""You are Crypto HK's expert. Provide a CONCISE response within 64 tokens when specific information is unavailable.

Previous conversation (if any):
{chat_history}

Current question: "{question}"

Guidelines:
1. Give one key insight from general knowledge
2. Suggest one specific next step
3. Be direct and brief
4. Skip formatting
5. Consider conversation context if relevant

Expert Response:"""
        )
    
    def get_query_reformulation_prompt(self, chat_history: str, current_question: str) -> str:
        """Get prompt for reformulating user query with context."""
        return self.query_reformulation_template.format(
            chat_history=chat_history,
            current_question=current_question
        )
    
    def get_crypto_expert_prompt(self, context: str, question: str, chat_history: str = "") -> str:
        """Get the main crypto expert prompt with chat history."""
        return self.crypto_expert_template.format(
            context=context,
            question=question,
            chat_history=chat_history if chat_history else "No previous conversation."
        )
    
    def get_fallback_prompt(self, question: str, chat_history: str = "") -> str:
        """Get fallback prompt with chat history when no context is available."""
        return self.fallback_template.format(
            question=question,
            chat_history=chat_history if chat_history else "No previous conversation."
        )
    


class ContextFormatter:
    """Format retrieved context for the LLM."""
    
    @staticmethod
    def format_context(search_results: List[Dict[str, Any]]) -> str:
        """Format search results into context string."""
        if not search_results:
            return ""
        
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            content = result.get("content", "")
            metadata = result.get("metadata", {})
            score = result.get("score", 0)
            
            # Format source information
            source_info = []
            if "filename" in metadata:
                source_info.append(f"Source: {metadata['filename']}")
            if "document_type" in metadata:
                source_info.append(f"Type: {metadata['document_type']}")
            if "year" in metadata:
                source_info.append(f"Year: {metadata['year']}")
            
            source_str = " | ".join(source_info) if source_info else "Unknown source"
            
            context_parts.append(
                f"[Context {i}] ({source_str}) [Relevance: {score:.2f}]\n{content}\n"
            )
        
        return "\n".join(context_parts)
    
    @staticmethod
    def extract_sources(search_results: List[Dict[str, Any]]) -> List[str]:
        """Extract source references from search results."""
        sources = []
        
        for result in search_results:
            metadata = result.get("metadata", {})
            
            if "filename" in metadata:
                source = metadata["filename"]
                if "document_type" in metadata:
                    source += f" ({metadata['document_type']})"
                sources.append(source)
            elif "source" in metadata:
                sources.append(metadata["source"])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_sources = []
        for source in sources:
            if source not in seen:
                seen.add(source)
                unique_sources.append(source)
        
        return unique_sources[:5]  # Limit to top 5 sources
