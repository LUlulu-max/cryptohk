import json
import os
from typing import Dict, Optional, Any
import logging as logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Set up basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StandardAnswersService:
    """Service to manage standard answers for SET_A questions."""
    
    def __init__(self):
        self.answers_data = {}
        self.loaded = False
        self._load_answers()
    
    def _load_answers(self):
        """Load standard answers from crypto_data.txt."""
        try:
            data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'crypto_data.txt')
            data_path = os.path.abspath(data_path)
            
            if os.path.exists(data_path):
                # 确保使用UTF-8编码并设置合适的错误处理
                with open(data_path, 'r', encoding='utf-8', errors='replace') as f:
                    content = f.read().strip()
                    
                    # 验证文件内容不为空
                    if not content:
                        logger.error(f"Standard answers file is empty: {data_path}")
                        return
                    
                    # Parse as JSON with UTF-8 support
                    try:
                        data = json.loads(content)
                    except json.JSONDecodeError as e:
                        logger.error(f"JSON decode error in standard answers: {e}")
                        # 尝试修复常见的编码问题
                        content = content.encode('utf-8').decode('utf-8')
                        data = json.loads(content)
                    
                    # Create mapping from ID to answer data
                    for item in data:
                        if 'id' in item and 'response' in item:
                            item_id = str(item['id'])
                            response_data = item.get('response', {})
                            
                            # 验证中文内容的编码 (Updated for trilingual dataset)
                            for chinese_key in ['traditional_chinese', 'simplified_chinese', 'chinese']:
                                if chinese_key in response_data:
                                    chinese_text = response_data[chinese_key]
                                    # 检查是否包含正确的中文字符
                                    if chinese_text and not any('\u4e00' <= char <= '\u9fff' for char in chinese_text):
                                        logger.warning(f"Question {item_id}: {chinese_key} text may have encoding issues")
                                        logger.warning(f"{chinese_key} text sample: {chinese_text[:50]}...")
                            
                            self.answers_data[item_id] = {
                                'question': item.get('question', {}),
                                'response': response_data,
                                'metadata': item.get('metadata', {})
                            }
                
                self.loaded = True
                logger.info(f"Loaded {len(self.answers_data)} standard answers from {data_path}")
                
                # 验证几个关键问题的加载情况 (Updated for trilingual dataset)
                test_ids = ['26', '29']
                for test_id in test_ids:
                    if test_id in self.answers_data:
                        response = self.answers_data[test_id]['response']
                        for lang_key in ['english', 'traditional_chinese', 'simplified_chinese']:
                            if lang_key in response:
                                sample = response[lang_key][:30]
                                try:
                                    logger.info(f"Question {test_id} {lang_key} sample: {sample}")
                                except UnicodeEncodeError:
                                    logger.info(f"Question {test_id} {lang_key} sample: [Chinese text]")
                
            else:
                logger.error(f"Standard answers file not found: {data_path}")
                
        except Exception as e:
            logger.error(f"Error loading standard answers: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            self.loaded = False
    
    def get_answer(self, question_id: str, language: str = 'english') -> Optional[str]:
        """
        Get standard answer for a question ID.
        
        Args:
            question_id: The question ID from BERT B classification
            language: Language preference ('english', 'traditional_chinese', 'simplified_chinese', 'chinese' for legacy)
        
        Returns:
            Standard answer string or None if not found
        """
        if not self.loaded:
            logger.warning("Standard answers not loaded")
            return None

        if question_id not in self.answers_data:
            logger.warning(f"Question ID {question_id} not found in standard answers")
            return None

        try:
            response_data = self.answers_data[question_id]['response']
            logger.info(f"Question {question_id} available languages: {list(response_data.keys())}")
            
            # Handle language mapping and fallback logic (Updated for trilingual dataset)
            if language == 'simplified_chinese':
                # For simplified Chinese, try simplified first, then traditional, then english
                for lang_key in ['simplified_chinese', 'traditional_chinese', 'english']:
                    if lang_key in response_data and response_data[lang_key]:
                        logger.info(f"Question {question_id}: Using {lang_key} for simplified_chinese request")
                        return response_data[lang_key]
            elif language == 'traditional_chinese' or language == 'chinese':
                # For traditional Chinese (or legacy 'chinese'), try traditional first, then simplified, then english
                for lang_key in ['traditional_chinese', 'simplified_chinese', 'english']:
                    if lang_key in response_data and response_data[lang_key]:
                        logger.info(f"Question {question_id}: Using {lang_key} for {language} request")
                        return response_data[lang_key]
            elif language == 'english':
                # For English, try english first, then fallback to any Chinese variant
                for lang_key in ['english', 'traditional_chinese', 'simplified_chinese']:
                    if lang_key in response_data and response_data[lang_key]:
                        logger.info(f"Question {question_id}: Using {lang_key} for english request")
                        return response_data[lang_key]
            else:
                # Unknown language, try direct match first
                if language in response_data and response_data[language]:
                    logger.info(f"Question {question_id}: Direct match for {language}")
                    return response_data[language]
                
                # Standard fallback order: english -> traditional_chinese -> simplified_chinese -> first available
                for lang_key in ['english', 'traditional_chinese', 'simplified_chinese']:
                    if lang_key in response_data and response_data[lang_key]:
                        logger.info(f"Question {question_id}: Fallback to {lang_key} for {language} request")
                        return response_data[lang_key]
            
            # Last resort: return first available response
            if response_data:
                first_key = list(response_data.keys())[0]
                first_value = response_data[first_key]
                if first_value:
                    logger.warning(f"Question {question_id}: Using first available response ({first_key}) for {language}")
                    return first_value
            
            logger.warning(f"Question {question_id}: No suitable response found for language {language}")
            return None
                
        except Exception as e:
            logger.error(f"Error retrieving answer for question {question_id}: {e}")
            return None

    def get_question_info(self, question_id: str) -> Optional[Dict[str, Any]]:
        """Get complete question information including metadata."""
        if not self.loaded or question_id not in self.answers_data:
            return None
        
        return self.answers_data[question_id]
    
    def get_all_question_ids(self) -> list:
        """Get all available question IDs."""
        return list(self.answers_data.keys())
    
    def is_valid_question_id(self, question_id: str) -> bool:
        """Check if a question ID exists in the database."""
        return self.loaded and question_id in self.answers_data
    
    def validate_bert_b_classification(self, bert_a_category: int, bert_b_class_id: int) -> dict:
        """
        Validate that BERT B classification is consistent with BERT A category.
        
        Args:
            bert_a_category: BERT A 4-class result (0, 1, 2, 3)
            bert_b_class_id: BERT B 30-class result (0-29)
            
        Returns:
            Dict with validation results
        """
        validation_result = {
            "is_valid": False,
            "expected_range": None,
            "actual_class": bert_b_class_id,
            "message": ""
        }
        
        if bert_a_category == 0:
            # SET_A should have BERT B classes 0-25
            expected_range = (0, 25)
            validation_result["expected_range"] = "0-25 (SET_A - general inquiries)"
            if 0 <= bert_b_class_id <= 25:
                validation_result["is_valid"] = True
                validation_result["message"] = f"Valid SET_A classification: {bert_b_class_id}"
            else:
                validation_result["message"] = f"Invalid SET_A classification: {bert_b_class_id} (expected 0-25)"
                
        elif bert_a_category == 1:
            # SET_B should have BERT B classes 26-29
            expected_range = (26, 29)
            validation_result["expected_range"] = "26-29 (SET_B - trading inquiries)"
            if 26 <= bert_b_class_id <= 29:
                validation_result["is_valid"] = True
                validation_result["message"] = f"Valid SET_B classification: {bert_b_class_id}"
            else:
                validation_result["message"] = f"Invalid SET_B classification: {bert_b_class_id} (expected 26-29)"
                
        elif bert_a_category == 2:
            # SET_C should not have BERT B classification
            validation_result["expected_range"] = "None (SET_C - thank you messages)"
            validation_result["message"] = f"SET_C should not use BERT B classification, but got {bert_b_class_id}"
            
        elif bert_a_category == 3:
            # SET_D should not have BERT B classification
            validation_result["expected_range"] = "None (SET_D - RAG system)"
            validation_result["message"] = f"SET_D should not use BERT B classification, but got {bert_b_class_id}"
            
        else:
            validation_result["message"] = f"Unknown BERT A category: {bert_a_category}"
        
        return validation_result
    
    def get_classification_stats(self) -> dict:
        """
        Get statistics about the loaded standard answers and their classification ranges.
        
        Returns:
            Dict with classification statistics
        """
        if not self.loaded:
            return {"error": "Standard answers not loaded"}
        
        stats = {
            "total_questions": len(self.answers_data),
            "set_a_questions": [],  # 0-25
            "set_b_questions": [],  # 26-29  
            "unclassified_questions": [],
            "language_coverage": {
                "english": 0,
                "simplified_chinese": 0,
                "traditional_chinese": 0
            }
        }
        
        for question_id in self.answers_data.keys():
            try:
                qid_int = int(question_id)
                if 0 <= qid_int <= 25:
                    stats["set_a_questions"].append(qid_int)
                elif 26 <= qid_int <= 29:
                    stats["set_b_questions"].append(qid_int)
                else:
                    stats["unclassified_questions"].append(qid_int)
            except ValueError:
                stats["unclassified_questions"].append(question_id)
            
            # Check language coverage
            response_data = self.answers_data[question_id].get('response', {})
            if response_data.get('english'):
                stats["language_coverage"]["english"] += 1
            if response_data.get('simplified_chinese'):
                stats["language_coverage"]["simplified_chinese"] += 1
            if response_data.get('traditional_chinese'):
                stats["language_coverage"]["traditional_chinese"] += 1
        
        # Sort the lists for better readability
        stats["set_a_questions"].sort()
        stats["set_b_questions"].sort() 
        stats["unclassified_questions"].sort()
        
        # Add summary
        stats["summary"] = {
            "set_a_count": len(stats["set_a_questions"]),
            "set_b_count": len(stats["set_b_questions"]),
            "unclassified_count": len(stats["unclassified_questions"]),
            "set_a_range": f"{min(stats['set_a_questions'])}-{max(stats['set_a_questions'])}" if stats["set_a_questions"] else "None",
            "set_b_range": f"{min(stats['set_b_questions'])}-{max(stats['set_b_questions'])}" if stats["set_b_questions"] else "None"
        }
        
        return stats
    
    def get_fixed_message(self, language: str = 'english') -> str:
        """
        DEPRECATED: This method was originally designed for SET_B fixed messages.
        
        However, according to the updated logic:
        - SET_A (category 0, BERT B classes 0-25): Uses get_answer() with BERT B classification
        - SET_B (category 1, BERT B classes 26-29): Uses get_answer() with BERT B classification  
        - SET_C (category 2): Uses thank you messages (handled in question_handler)
        - SET_D (category 3): Uses RAG system (no standard answers)
        
        This method is kept for compatibility but should not be used in the main pipeline.
        Both SET_A and SET_B should use get_answer() with their respective BERT B class IDs.
        """
        logger.warning("get_fixed_message() is deprecated. SET_B should use get_answer() with BERT B classification.")
        
        messages = {
            'english': "Your question has been received. Please wait for a human agent to respond.",
            'zh-hans': "您的问题已收到，请稍候，将有专人为您处理。",
            'zh-hant': "您的問題已收到，請稍候，將有專人為您處理。",
            'simplified_chinese': "您的问题已收到，请稍候，将有专人为您处理。",
            'traditional_chinese': "您的問題已收到，請稍候，將有專人為您處理。",
            'chinese': "您的問題已收到，請稍候，將有專人為您處理。"  # 默认繁体中文
        }
        
        return messages.get(language, messages['english'])


# Global instance
_standard_answers_service = None

def get_standard_answers_service() -> StandardAnswersService:
    """Get or create the global standard answers service instance."""
    global _standard_answers_service
    if _standard_answers_service is None:
        _standard_answers_service = StandardAnswersService()
    return _standard_answers_service 