from typing import Optional
from src.models.schemas import ChatRequest, ChatResponse, ClassificationResult, QuestionType
from src.services.pipeline_classifier import get_pipeline_classifier
from src.services.standard_answers import get_standard_answers_service
from src.rag.core import RAGSystem
import time
import logging as logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Set up basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



class QuestionHandler:
    """Handler for processing questions based on classification results."""
    
    def __init__(self, rag_system: Optional[RAGSystem] = None):
        self.pipeline_classifier = get_pipeline_classifier()
        self.standard_answers_service = get_standard_answers_service()
        self.rag_system = rag_system
    
    def process_question(self, request: ChatRequest) -> ChatResponse:
        """
        Main entry point for processing questions through the pipeline classification workflow.
        
        Workflow:
        1. Pipeline classification to determine routing strategy
        2. Route based on decision: standard_answer, no_response, or rag_retrieval
        3. Fallback to RAG on any error
        
        Key Change: Category 3 (basic_crypto_knowledge) now routes to RAG instead of gemma3 direct generation
        """
        try:
            # Classify using pipeline classifier
            classification_data = self.pipeline_classifier.classify_message(request.message)
            routing_decision = classification_data["routing_decision"]
            
            # Create classification result for compatibility
            bert_a_data = classification_data["bert_a_4class"]
            classification_result = ClassificationResult(
                question_type=self._map_to_question_type(bert_a_data["class_id"]),
                confidence=classification_data["pipeline_confidence"],
                bert_a_label=bert_a_data["class_name"]
            )
            
            # Add BERT B data if available
            if classification_data.get("bert_b_30class"):
                bert_b_data = classification_data["bert_b_30class"]
                classification_result.bert_b_label = bert_b_data["class_name"]
                classification_result.bert_b_confidence = bert_b_data["confidence"]
            
            logger.info(f"Pipeline classification: {routing_decision}, confidence: {classification_data['pipeline_confidence']:.3f}")
            
            # Route based on pipeline decision
            if routing_decision == "standard_answer":
                return self._handle_standard_answer(request, classification_result, classification_data)
            elif routing_decision == "no_response":
                return self._handle_no_response(request, classification_result)
            elif routing_decision == "rag_retrieval":
                return self._handle_rag_retrieval(request, classification_result)
            else:
                # Unknown routing decision - default to RAG
                logger.warning(f"Unknown routing decision: {routing_decision}, defaulting to RAG")
                return self._handle_rag_retrieval(request, classification_result)
                
        except Exception as e:
            logger.error(f"Error in question processing: {e}")
            # Fallback to RAG on error
            return self._handle_rag_retrieval(request, ClassificationResult(
                question_type=QuestionType.SET_D,
                confidence=0.0
            ))
    
    def _map_to_question_type(self, class_id: int) -> QuestionType:
        """Map 4-class classification result to QuestionType enum."""
        mapping = {
            0: QuestionType.SET_A,  # general_inquiry -> standard answers
            1: QuestionType.SET_A,  # trading_service -> standard answers  
            2: QuestionType.SET_C,  # unrelated_questions -> ignore
            3: QuestionType.SET_D   # basic_crypto_knowledge -> RAG
        }
        return mapping.get(class_id, QuestionType.SET_D)
    
    def _handle_standard_answer(self, request: ChatRequest, classification: ClassificationResult, classification_data: dict) -> ChatResponse:
        """Handle standard answer routing (categories 0 and 1)."""
        try:
            bert_b_data = classification_data.get("bert_b_30class")
            if not bert_b_data:
                logger.warning("No BERT B classification data available for standard answer")
                return self._handle_rag_retrieval(request, classification)
            
            question_id = str(bert_b_data["class_id"])
            bert_b_confidence = bert_b_data["confidence"]
            
            # Get language preference
            language = self._detect_language(request.message)
            
            # Get standard answer
            standard_answer = self.standard_answers_service.get_answer(question_id, language)
            
            # Special handling: index 24 -> Hardware wallet poster image
            if question_id == "24":
                image_url = "/static/hardware_wallets.jpg"
                info_text = standard_answer or "Cold Wallet Type & Price overview. See the image. Reply '文字版' to get a text version."
                return ChatResponse(
                    response=info_text,
                    sources=["Cold Wallet Poster"],
                    confidence=bert_b_confidence,
                    user_id=request.user_id,
                    classification=classification,
                    response_type="standard",
                    image_url=image_url
                )
            
            if standard_answer:
                logger.info(f"Returning standard answer for question {question_id}")
                return ChatResponse(
                    response=standard_answer,
                    sources=[f"Standard Answer #{question_id}"],
                    confidence=bert_b_confidence,
                    user_id=request.user_id,
                    classification=classification,
                    response_type="standard"
                )
            else:
                # Fallback to RAG if no standard answer found
                logger.warning(f"No standard answer found for question {question_id}, falling back to RAG")
                return self._handle_rag_retrieval(request, classification)
                
        except Exception as e:
            logger.error(f"Error in standard answer handling: {e}")
            return self._handle_rag_retrieval(request, classification)
    
    def _handle_no_response(self, request: ChatRequest, classification: ClassificationResult) -> ChatResponse:
        """Handle no response routing (category 2)."""
        try:
            logger.info("No response routing - question ignored")
            return ChatResponse(
                response="Thanks for your inquiry.",
                sources=[],
                confidence=classification.confidence,
                user_id=request.user_id,
                classification=classification,
                response_type="ignored"
            )
        except Exception as e:
            logger.error(f"Error in no response handling: {e}")
            return ChatResponse(
                response="",
                sources=[],
                confidence=0.0,
                user_id=request.user_id,
                classification=classification,
                response_type="ignored"
            )
    
    def _handle_rag_retrieval(self, request: ChatRequest, classification: ClassificationResult) -> ChatResponse:
        """Handle RAG retrieval routing (category 3 and fallback)."""
        try:
            if self.rag_system:
                logger.info("Processing with RAG retrieval system")
                response = self.rag_system.process_query(request)
                
                # Add classification info to response
                response.classification = classification
                response.response_type = "rag"
                
                return response
            else:
                logger.error("RAG system not available")
                return ChatResponse(
                    response="I'm sorry, but I'm unable to process your question at the moment. Please try again later.",
                    sources=[],
                    confidence=0.0,
                    user_id=request.user_id,
                    classification=classification,
                    response_type="error"
                )
        except Exception as e:
            logger.error(f"Error in RAG retrieval handling: {e}")
            return ChatResponse(
                response="I'm sorry, but I encountered an error processing your question. Please try again.",
                sources=[],
                confidence=0.0,
                user_id=request.user_id,
                classification=classification,
                response_type="error"
            )
    

    
    def _detect_language(self, text: str) -> str:
        """
        Simple language detection based on character presence.
        Returns 'chinese' if Chinese characters detected, 'english' otherwise.
        """
        chinese_chars = any('\u4e00' <= char <= '\u9fff' for char in text)
        return 'chinese' if chinese_chars else 'english'
    
    def get_classification_info(self) -> dict:
        """Get information about the pipeline classification service."""
        return {
            "pipeline_classifier_loaded": hasattr(self.pipeline_classifier, 'model_a') and self.pipeline_classifier.model_a is not None,
            "bert_a_loaded": hasattr(self.pipeline_classifier, 'model_a') and self.pipeline_classifier.model_a is not None,
            "bert_b_loaded": hasattr(self.pipeline_classifier, 'model_b') and self.pipeline_classifier.model_b is not None,
            "device": str(self.pipeline_classifier.device) if hasattr(self.pipeline_classifier, 'device') else "unknown",
            "standard_answers_loaded": self.standard_answers_service.loaded,
            "rag_system_available": self.rag_system is not None
        } 