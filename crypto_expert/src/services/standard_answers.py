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
                with open(data_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    # Parse as JSON
                    data = json.loads(content)
                    
                    # Create mapping from ID to answer data
                    for item in data:
                        if 'id' in item and 'response' in item:
                            self.answers_data[str(item['id'])] = {
                                'question': item.get('question', {}),
                                'response': item.get('response', {}),
                                'metadata': item.get('metadata', {})
                            }
                
                self.loaded = True
                logger.info(f"Loaded {len(self.answers_data)} standard answers from {data_path}")
                
            else:
                logger.error(f"Standard answers file not found: {data_path}")
                
        except Exception as e:
            logger.error(f"Error loading standard answers: {e}")
            self.loaded = False
    
    def get_answer(self, question_id: str, language: str = 'english') -> Optional[str]:
        """
        Get standard answer for a question ID.
        
        Args:
            question_id: The question ID from BERT B classification
            language: Language preference ('english' or 'chinese')
        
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
            logger.info(response_data)
            # Try to get the requested language, fallback to available language
            if language in response_data:
                return response_data[language]
            elif 'english' in response_data:
                return response_data['english']
            elif 'chinese' in response_data:
                return response_data['chinese']
            else:
                # Return first available response
                return list(response_data.values())[0] if response_data else None
                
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
    
    def get_fixed_message(self, language: str = 'english') -> str:
        """
        Get fixed message for SET_B questions.
        This is a placeholder - you can customize later.
        """
        if language == 'chinese':
            return "您的問題已收到，請稍候，將有專人為您處理。"
        else:
            return "Your question has been received. Please wait for a human agent to respond."


# Global instance
_standard_answers_service = None

def get_standard_answers_service() -> StandardAnswersService:
    """Get or create the global standard answers service instance."""
    global _standard_answers_service
    if _standard_answers_service is None:
        _standard_answers_service = StandardAnswersService()
    return _standard_answers_service 