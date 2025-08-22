from typing import Optional
from src.models.schemas import ChatRequest, ChatResponse, ClassificationResult, QuestionType
from src.services.pipeline_classifier import get_pipeline_classifier
from src.services.standard_answers import get_standard_answers_service
from src.rag.core import RAGSystem
import time
import logging as logging
from dotenv import load_dotenv
import unicodedata

# Load environment variables
load_dotenv("config/.env")

# Set up basic logging with UTF-8 support
import sys
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.detach())
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.detach())

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def fix_encoding(text: str) -> str:
    """
    Fix common encoding issues with Chinese text.
    Handles cases where Chinese characters are incorrectly encoded/decoded.
    """
    try:
        # 对于正常的中文文本，直接返回，不要过度处理
        if any('\u4e00' <= char <= '\u9fff' for char in text):
            # 包含中文字符，可能是正常文本，只做基本规范化
            normalized = unicodedata.normalize('NFC', text)
            logger.info(f"Chinese text detected, using normalized version: {normalized[:20]}...")
            return normalized
        
        # 检查是否有明显的编码问题（问号或替换字符）
        if '�' in text or (text.count('?') > len(text) // 3):
            logger.warning(f"Detected potential encoding corruption in: {text}")
            # 对于严重损坏的文本，返回原文
            return text
            
        # 对于可能的Latin-1编码问题，尝试恢复
        if any(ord(char) > 127 and ord(char) < 256 for char in text):
            try:
                # 尝试作为Latin-1重新解码为UTF-8
                recovered = text.encode('latin-1').decode('utf-8')
                logger.info(f"Recovered text from encoding issue: {text} -> {recovered}")
                return recovered
            except (UnicodeError, UnicodeDecodeError):
                pass
        
        # 默认返回规范化的文本
        return unicodedata.normalize('NFC', text)
        
    except Exception as e:
        logger.warning(f"Could not fix encoding for text: {text}, error: {e}")
        return text



class QuestionHandler:
    """Handler for processing questions based on classification results."""
    
    def __init__(self, rag_system: Optional[RAGSystem] = None):
        self.pipeline_classifier = get_pipeline_classifier()
        self.standard_answers_service = get_standard_answers_service()
        self.rag_system = rag_system
    
    def process_question(self, request: ChatRequest, conversation_id: str = None, reformulated_query: str = None) -> ChatResponse:
        """
        Main entry point for processing questions through the pipeline classification workflow.
        
        Workflow:
        1. IMPORTANT: request.message should already contain the query to be classified
           (either original query OR reformulated query from chat.py)
        2. Pipeline classification (BERT A + BERT B) on request.message
        3. Route based on classification result: standard_answer, no_response, or rag_retrieval
        4. Fallback to RAG on any error
        
        Key Change: Category 3 (basic_crypto_knowledge) now routes to RAG instead of gemma3 direct generation
        
        Args:
            request: The chat request with message to be classified
            conversation_id: Optional conversation ID for tracking chat history
            reformulated_query: The reformulated query if reformulation occurred (for response metadata)
        """
        try:
            # Fix encoding issues first
            original_message = request.message
            fixed_message = fix_encoding(request.message)
            
            if fixed_message != original_message:
                logger.info(f"Applied encoding fix: {original_message[:30]}... -> {fixed_message[:30]}...")
                request.message = fixed_message
            
            # Fix encoding issues and detect Chinese characters
            has_chinese_chars = any('\u4e00' <= char <= '\u9fff' for char in request.message)
            try:
                logger.info(f"🔍 Classifying message: {request.message[:50]}... (has Chinese: {has_chinese_chars})")
                if reformulated_query:
                    logger.info(f"💡 This is a reformulated query from original")
            except UnicodeEncodeError:
                logger.info(f"🔍 Classifying message: [Chinese text]... (has Chinese: {has_chinese_chars})")
                if reformulated_query:
                    logger.info(f"💡 This is a reformulated query from original")
            
            # Classify using pipeline classifier - THIS IS THE KEY: we classify request.message
            # which should already contain the reformulated query if reformulation occurred
            classification_data = self.pipeline_classifier.classify_message(request.message)
            routing_decision = classification_data["routing_decision"]
            
            # Override incorrect classification for Chinese basic crypto questions
            if has_chinese_chars:
                # Force language info correction
                if 'language_info' not in classification_data or classification_data['language_info']['variant'] == 'en':
                    logger.warning("Correcting language detection for Chinese text")
                    classification_data['language_info'] = {
                        'variant': 'zh-hans',
                        'language_code': 'zh',
                        'confidence': 0.9
                    }
                
                # Check for crypto-related terms and override routing if needed
                crypto_terms = ['比特币', '以太坊', '加密货币', '区块链', '挖矿', 'usdt', 'btc', 'eth']
                if any(term in request.message.lower() for term in crypto_terms):
                    logger.info("Detected Chinese crypto question - routing to RAG")
                    routing_decision = "rag_retrieval"
                    classification_data["routing_decision"] = "rag_retrieval"
                
                # Check for unrelated questions (weather, etc.)
                unrelated_terms = ['天气', '气候', '温度', '下雨', '晴天']
                if any(term in request.message for term in unrelated_terms):
                    logger.info("Detected unrelated Chinese question - routing to thank_you")
                    routing_decision = "thank_you"
                    classification_data["routing_decision"] = "thank_you"
            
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
            logger.info(f"Question type: {classification_result.question_type}")
            
            # Route based on question type (determined by class_id mapping)
            if classification_result.question_type in [QuestionType.SET_A, QuestionType.SET_B]:
                # Both SET_A (category 0) and SET_B (category 1) use BERT B classification + standard answers
                return self._handle_standard_answer(request, classification_result, classification_data, conversation_id, reformulated_query)
            elif classification_result.question_type == QuestionType.SET_C:
                # SET_C (category 2) - unrelated questions, return thank you message
                return self._handle_thank_you(request, classification_result, classification_data, conversation_id, reformulated_query)
            elif classification_result.question_type == QuestionType.SET_D:
                # SET_D (category 3) - basic crypto knowledge, use RAG
                return self._handle_rag_retrieval(request, classification_result, classification_data, conversation_id, reformulated_query)
            else:
                # Unknown question type - default to RAG
                logger.warning(f"Unknown question type: {classification_result.question_type}, defaulting to RAG")
                return self._handle_rag_retrieval(request, classification_result, classification_data, conversation_id, reformulated_query)
                
        except Exception as e:
            logger.error(f"Error in question processing: {e}")
            # Fallback to RAG on error - 确保传递语言信息
            try:
                # 尝试从原始消息检测语言作为fallback
                has_chinese_chars = any('\u4e00' <= char <= '\u9fff' for char in request.message)
                if has_chinese_chars:
                    # 简单的简繁体检测
                    simplified_chars = ['什么', '比特币', '货币', '问题']
                    has_simplified = any(char in request.message for char in simplified_chars)
                    
                    fallback_language_info = {
                        "variant": "zh-hans" if has_simplified else "zh-hant",
                        "language_code": "zh",
                        "confidence": 0.8
                    }
                else:
                    fallback_language_info = {
                        "variant": "en",
                        "language_code": "en", 
                        "confidence": 0.9
                    }
                
                fallback_classification_data = {"language_info": fallback_language_info}
                
                logger.info(f"Using fallback language detection: {fallback_language_info['variant']}")
                return self._handle_rag_retrieval(request, ClassificationResult(
                    question_type=QuestionType.SET_D,
                    confidence=0.0
                ), fallback_classification_data, conversation_id, reformulated_query)
            except:
                # 最终fallback，默认英文
                return self._handle_rag_retrieval(request, ClassificationResult(
                    question_type=QuestionType.SET_D,
                    confidence=0.0
                ), {"language_info": {"variant": "en", "language_code": "en"}}, conversation_id, reformulated_query)
    
    def _map_to_question_type(self, class_id: int) -> QuestionType:
        """Map 4-class classification result to QuestionType enum."""
        mapping = {
            0: QuestionType.SET_A,  # general_inquiry (0-25) -> BERT B + standard answers
            1: QuestionType.SET_B,  # trading_service (26-29) -> BERT B + standard answers  
            2: QuestionType.SET_C,  # unrelated_questions -> ignore/thank you
            3: QuestionType.SET_D   # basic_crypto_knowledge -> RAG
        }
        return mapping.get(class_id, QuestionType.SET_D)
    
    def _handle_standard_answer(self, request: ChatRequest, classification: ClassificationResult, classification_data: dict, conversation_id: str = None, reformulated_query: str = None) -> ChatResponse:
        """Handle standard answer routing (SET_A: category 0, SET_B: category 1) with language-aware responses.
        
        Both SET_A (general inquiries) and SET_B (trading related) use the same logic:
        1. Use BERT B to get specific question classification (0-29)
        2. Look up the corresponding standard answer from the data file
        3. Return language-appropriate response
        
        Note: This method should ONLY be called for SET_A and SET_B, which require BERT B classification.
        """
        try:
            # Verify this is the correct question type
            if classification.question_type not in [QuestionType.SET_A, QuestionType.SET_B]:
                logger.error(f"_handle_standard_answer called for wrong question type: {classification.question_type}")
                return self._handle_rag_retrieval(request, classification, classification_data)
            
            # For SET_A and SET_B, BERT B data must be available
            bert_b_data = classification_data.get("bert_b_30class")
            if not bert_b_data:
                logger.error(f"No BERT B classification data available for {classification.question_type}")
                logger.error("This indicates a bug in the pipeline classifier logic!")
                return self._handle_rag_retrieval(request, classification, classification_data)
            
            question_id = str(bert_b_data["class_id"])
            bert_b_confidence = bert_b_data["confidence"]
            
            # Log which set we're handling
            question_type = classification.question_type
            logger.info(f"Handling {question_type} with BERT B classification: question_id={question_id}, confidence={bert_b_confidence:.3f}")
            
            # Validate BERT B classification range based on question type
            if classification.question_type == QuestionType.SET_A and not (0 <= bert_b_data["class_id"] <= 25):
                logger.warning(f"SET_A question got BERT B class {bert_b_data['class_id']}, expected 0-25")
            elif classification.question_type == QuestionType.SET_B and not (26 <= bert_b_data["class_id"] <= 29):
                logger.warning(f"SET_B question got BERT B class {bert_b_data['class_id']}, expected 26-29")
            
            # Get language information from classification data
            language_info = classification_data.get("language_info", {})
            variant = language_info.get("variant", "en")
            
            # Improved language mapping for standard answers service (Updated for trilingual dataset)
            # Strategy: Try specific language variant first, then fallback appropriately
            if variant == 'zh-hans':
                # For simplified Chinese, try simplified first, then traditional, then english
                language_priority = ['simplified_chinese', 'traditional_chinese', 'english']
            elif variant == 'zh-hant':
                # For traditional Chinese, try traditional first, then simplified, then english  
                language_priority = ['traditional_chinese', 'simplified_chinese', 'english']
            else:
                # For English and other languages
                language_priority = ['english', 'traditional_chinese', 'simplified_chinese']
            
            # Try languages in priority order
            standard_answer = None
            used_language = None
            for lang in language_priority:
                test_answer = self.standard_answers_service.get_answer(question_id, lang)
                if test_answer:
                    standard_answer = test_answer
                    used_language = lang
                    break
            
            # If no answer found with priority system, use original simple mapping as fallback
            if not standard_answer:
                if variant.startswith('zh'):
                    language = 'chinese'
                else:
                    language = 'english'
                standard_answer = self.standard_answers_service.get_answer(question_id, language)
                used_language = language
            
            # Get standard answer (already handled above with priority system)
            # standard_answer and used_language are already set
            
            # Log the language selection process
            logger.info(f"Language variant: {variant}, Priority: {language_priority if 'language_priority' in locals() else 'fallback'}")
            logger.info(f"Using language: {used_language}, Found answer: {bool(standard_answer)}")
            
            # Special handling: index 24 -> Hardware wallet poster image
            if question_id == "24":
                image_url = "/static/hardware_wallets.jpg"
                
                # Language-specific messages for hardware wallet info
                hw_messages = {
                    'en': "Cold Wallet Type & Price overview. See the image. Reply '文字版' to get a text version.",
                    'zh-hans': "冷钱包类型和价格总览。请查看图片。回复'文字版'获取文字版本。",
                    'zh-hant': "冷錢包類型和價格總覽。請查看圖片。回覆「文字版」獲取文字版本。"
                }
                
                info_text = hw_messages.get(variant, hw_messages['en'])
                if standard_answer:
                    info_text = standard_answer
                    
                return ChatResponse(
                    response=info_text,
                    sources=["Cold Wallet Poster"],
                    confidence=bert_b_confidence,
                    user_id=request.user_id,
                    conversation_id=conversation_id,
                    reformulated_query=reformulated_query,
                    classification=classification,
                    response_type="standard",
                    image_url=image_url
                )
            
            if standard_answer:
                logger.info(f"Returning standard answer for question {question_id} in language {used_language} (variant: {variant})")
                return ChatResponse(
                    response=standard_answer,
                    sources=[f"Standard Answer #{question_id}"],
                    confidence=bert_b_confidence,
                    user_id=request.user_id,
                    conversation_id=conversation_id,
                    reformulated_query=reformulated_query,
                    classification=classification,
                    response_type="standard"
                )
            else:
                # Fallback to RAG if no standard answer found
                logger.warning(f"No standard answer found for question {question_id} in any language, falling back to RAG")
                return self._handle_rag_retrieval(request, classification, classification_data, conversation_id, reformulated_query)
                
        except Exception as e:
            logger.error(f"Error in standard answer handling: {e}")
            return self._handle_rag_retrieval(request, classification, classification_data, conversation_id, reformulated_query)
    
    def _handle_thank_you(self, request: ChatRequest, classification: ClassificationResult, classification_data: dict, conversation_id: str = None, reformulated_query: str = None) -> ChatResponse:
        """Handle thank you routing (category 2) with language-aware responses."""
        try:
            logger.info("Thank you routing - providing language-appropriate response")
            
            # Get language information from classification data
            language_info = classification_data.get("language_info", {})
            variant = language_info.get("variant", "en")
            
            # Language-specific thank you messages
            thank_you_messages = {
                'en': "Thank you for your inquiry. How can we help you?",
                'zh-hans': "感谢您的咨询。我们能帮您什么？",
                'zh-hant': "感謝您的諮詢。我們能幫您什麼？"
            }
            
            # Get appropriate message based on detected language
            response_text = thank_you_messages.get(variant, thank_you_messages['en'])
            
            return ChatResponse(
                response=response_text,
                sources=[],
                confidence=classification.confidence,
                user_id=request.user_id,
                conversation_id=conversation_id,
                reformulated_query=reformulated_query,
                classification=classification,
                response_type="thank_you"
            )
        except Exception as e:
            logger.error(f"Error in thank you handling: {e}")
            return ChatResponse(
                response="Thank you for your inquiry.",
                sources=[],
                confidence=0.0,
                user_id=request.user_id,
                conversation_id=conversation_id,
                reformulated_query=reformulated_query,
                classification=classification,
                response_type="thank_you"
            )
    
    def _handle_rag_retrieval(self, request: ChatRequest, classification: ClassificationResult, classification_data: dict = None, conversation_id: str = None, reformulated_query: str = None) -> ChatResponse:
        """Handle RAG retrieval routing (category 3 and fallback) with language awareness."""
        try:
            if self.rag_system:
                logger.info("Processing with RAG retrieval system")
                
                # Extract language information from classification_data
                language_info = None
                if classification_data and "language_info" in classification_data:
                    language_info = classification_data["language_info"]
                
                # Prepare request with classification context
                enhanced_request = ChatRequest(
                    message=request.message,
                    user_id=request.user_id,
                    context={
                        'classification': 3,  # Force category 3 for RAG
                        'conversation_id': getattr(request, 'conversation_id', None)
                    }
                )
                
                response = self.rag_system.process_query(enhanced_request, language_info)
                
                # Add classification info to response
                response.classification = classification
                response.response_type = "rag"
                response.conversation_id = conversation_id
                response.reformulated_query = reformulated_query
                
                return response
            else:
                logger.error("RAG system not available")
                
                # Language-specific error messages
                language_info = classification_data.get("language_info", {}) if classification_data else {}
                lang_variant = language_info.get('variant', 'en')
                
                error_messages = {
                    'en': "I'm sorry, but I'm unable to process your question at the moment. Please try again later.",
                    'zh-hans': "抱歉，我目前无法处理您的问题。请稍后再试。",
                    'zh-hant': "抱歉，我目前無法處理您的問題。請稍後再試。"
                }
                
                error_message = error_messages.get(lang_variant, error_messages['en'])
                
                return ChatResponse(
                    response=error_message,
                    sources=[],
                    confidence=0.0,
                    user_id=request.user_id,
                    conversation_id=conversation_id,
                    reformulated_query=reformulated_query,
                    classification=classification,
                    response_type="error"
                )
        except Exception as e:
            logger.error(f"Error in RAG retrieval handling: {e}")
            
            # Language-specific error messages for exceptions
            error_messages = {
                'en': "I'm sorry, but I encountered an error processing your question. Please try again.",
                'zh-hans': "抱歉，处理您的问题时遇到了错误。请重试。",
                'zh-hant': "抱歉，處理您的問題時遇到了錯誤。請重試。"
            }
            
            # Try to get language from classification data
            variant = 'en'
            if classification_data and "language_info" in classification_data:
                variant = classification_data["language_info"].get("variant", "en")
            
            error_message = error_messages.get(variant, error_messages['en'])
            
            return ChatResponse(
                response=error_message,
                sources=[],
                confidence=0.0,
                user_id=request.user_id,
                conversation_id=conversation_id,
                reformulated_query=reformulated_query,
                classification=classification,
                response_type="error"
            )
    

    
    def _detect_language(self, text: str) -> str:
        """
        Enhanced language detection with simplified/traditional Chinese distinction.
        Returns 'simplified_chinese', 'traditional_chinese', or 'english'.
        """
        # Check if text contains Chinese characters
        chinese_chars = any('\u4e00' <= char <= '\u9fff' for char in text)
        
        if not chinese_chars:
            return 'english'
        
        # Define character sets for distinction
        simplified_chars = {
            '们', '个', '会', '时', '来', '对', '现', '说', '这', '还', '过', '没', '开', '关',
            '见', '长', '点', '动', '经', '学', '问', '当', '应', '发', '话', '声', '头', '电',
            '车', '门', '间', '书', '样', '进', '师', '钱', '数', '调', '机', '实', '认', '种',
            '变', '体', '处', '张', '达', '阵', '务', '连', '运', '标', '准', '区', '报', '统',
            '传', '导', '结', '极', '据', '层', '级', '线', '态', '环', '营', '轻', '确', '划',
            '广', '优', '选', '专', '项', '团', '计', '议', '类', '题', '产', '业', '设', '备',
            '网', '际', '术', '价', '质', '险', '维', '护', '负', '责', '约', '费'
        }
        
        traditional_chars = {
            '們', '個', '會', '時', '來', '對', '現', '說', '這', '還', '過', '沒', '開', '關',
            '見', '長', '點', '動', '經', '學', '問', '當', '應', '發', '話', '聲', '頭', '電',
            '車', '門', '間', '書', '樣', '進', '師', '錢', '數', '調', '機', '實', '認', '種',
            '變', '體', '處', '張', '達', '陣', '務', '連', '運', '標', '準', '區', '報', '統',
            '傳', '導', '結', '極', '據', '層', '級', '線', '態', '環', '營', '輕', '確', '劃',
            '廣', '優', '選', '專', '項', '團', '計', '議', '類', '題', '產', '業', '設', '備',
            '網', '際', '術', '價', '質', '險', '維', '護', '負', '責', '約', '費',
            # 香港粤语特有字符
            '係', '嘅', '咗', '喺', '佢', '咁', '啲', '嗰', '咩', '咪', '咋', '啫', '嘢', '冇',
            '乜', '嚟', '攞', '搵', '諗', '睇', '聽', '講', '俾', '畀', '唔', '啦', '囉', '㗎', '喇'
        }
        
        # Count occurrences of simplified and traditional specific characters
        simplified_score = sum(1 for char in text if char in simplified_chars)
        traditional_score = sum(1 for char in text if char in traditional_chars)
        
        # Determine language based on scores
        if traditional_score > simplified_score:
            return 'traditional_chinese'
        elif simplified_score > 0:
            return 'simplified_chinese'
        else:
            # No specific markers found, use common terms to guess
            simplified_terms = ['什么', '货币', '问题', '怎么', '这个', '那个']
            traditional_terms = ['什麼', '貨幣', '問題', '怎麼', '這個', '那個']
            
            if any(term in text for term in simplified_terms):
                return 'simplified_chinese'
            elif any(term in text for term in traditional_terms):
                return 'traditional_chinese'
            else:
                # Default to simplified Chinese for unknown Chinese text
                return 'simplified_chinese'
    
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