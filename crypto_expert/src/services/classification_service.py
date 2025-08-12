import torch
from transformers import BertTokenizer, BertForSequenceClassification
import json
import os
from typing import Dict, Tuple, Optional
import logging as logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Set up basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClassificationService:
    """Service for BERT-based question classification using two-stage approach."""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bert_a_model = None
        self.bert_a_tokenizer = None
        self.bert_a_id2label = {}
        
        self.bert_b_model = None
        self.bert_b_tokenizer = None
        self.bert_b_id2label = {}
        
        self.loaded = False
        self._load_models()
    
    def _load_models(self):
        """Load both BERT A and BERT B models."""
        try:
            # Load BERT A model (main classifier - 0~3 classes)
            bert_a_path = os.path.join(os.path.dirname(__file__), '..', '..', 'bert_finetuned_A', 'classification_model', 'final')
            bert_a_path = os.path.abspath(bert_a_path)
            
            if os.path.exists(bert_a_path):
                self.bert_a_tokenizer = BertTokenizer.from_pretrained(bert_a_path)
                self.bert_a_model = BertForSequenceClassification.from_pretrained(bert_a_path)
                self.bert_a_model.eval()
                self.bert_a_model.to(self.device)
                
                # Load id2label mapping
                config_path = os.path.join(bert_a_path, 'config.json')
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                self.bert_a_id2label = {int(k): v for k, v in config.get('id2label', {}).items()}
                
                logger.info(f"BERT A model loaded successfully from {bert_a_path}")
            else:
                logger.error(f"BERT A model path not found: {bert_a_path}")
                return
            
            # Load BERT B model (intent classifier for 0~1 classes)
            bert_b_path = os.path.join(os.path.dirname(__file__), '..', '..', 'bert_finetuned_B', 'bert_finetuned', 'model')
            bert_b_path = os.path.abspath(bert_b_path)
            
            if os.path.exists(bert_b_path):
                self.bert_b_tokenizer = BertTokenizer.from_pretrained(bert_b_path)
                self.bert_b_model = BertForSequenceClassification.from_pretrained(bert_b_path)
                self.bert_b_model.eval()
                self.bert_b_model.to(self.device)
                
                # Load id2label mapping
                config_path = os.path.join(bert_b_path, 'config.json')
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                self.bert_b_id2label = {int(k): v for k, v in config.get('id2label', {}).items()}
                
                logger.info(f"BERT B model loaded successfully from {bert_b_path}")
            else:
                logger.error(f"BERT B model path not found: {bert_b_path}")
                return
            
            self.loaded = True
            logger.info("Classification service initialized successfully")
            
        except Exception as e:
            logger.error(f"Error loading classification models: {e}")
            self.loaded = False
    
    def classify_main_category(self, text: str) -> Tuple[int, float]:
        """
        First stage classification using BERT A to determine main category (0~3).
        
        Returns:
            Tuple[int, float]: (category, confidence)
            - category: 0, 1, 2, or 3
            - 0~1: Use BERT-B for intent classification + knowledge base
            - 2: Ignore
            - 3: Use gemma3 for answer
        """
        if not self.loaded or self.bert_a_model is None:
            logger.error("BERT A model not loaded")
            return 3, 0.0  # Default to gemma3 on error
        
        try:
            # Tokenize input
            inputs = self.bert_a_tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                padding="max_length", 
                max_length=64
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get prediction
            with torch.no_grad():
                outputs = self.bert_a_model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=1)
                pred_id = torch.argmax(outputs.logits, dim=1).item()
                confidence = probabilities[0][pred_id].item()
                
                # Get predicted category (0~3)
                category = int(self.bert_a_id2label.get(pred_id, str(pred_id)))
                
                logger.info(f"BERT A Classification - Text: '{text[:50]}...', Category: {category}, Confidence: {confidence:.3f}")
                return category, confidence
                
        except Exception as e:
            logger.error(f"Error in BERT A classification: {e}")
            return 3, 0.0  # Default to gemma3 on error
    
    def classify_intent(self, text: str) -> Tuple[str, float]:
        """
        Second stage classification using BERT B for category 0~1 questions.
        Maps to specific intent IDs for knowledge base lookup.
        
        Returns:
            Tuple[str, float]: (intent_id, confidence)
            - intent_id: String ID for knowledge base lookup
        """
        if not self.loaded or self.bert_b_model is None:
            logger.error("BERT B model not loaded")
            return "1", 0.0  # Default to first intent
        
        try:
            # Tokenize input
            inputs = self.bert_b_tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                padding="max_length", 
                max_length=64
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get prediction
            with torch.no_grad():
                outputs = self.bert_b_model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=1)
                pred_id = torch.argmax(outputs.logits, dim=1).item()
                confidence = probabilities[0][pred_id].item()
                
                # Get predicted intent ID
                intent_id = self.bert_b_id2label.get(pred_id, str(pred_id))
                
                logger.info(f"BERT B Classification - Text: '{text[:50]}...', Intent: {intent_id}, Confidence: {confidence:.3f}")
                return intent_id, confidence
                
        except Exception as e:
            logger.error(f"Error in BERT B classification: {e}")
            return "1", 0.0  # Default to first intent on error
    
    def get_model_info(self) -> Dict[str, any]:
        """Get information about loaded models."""
        return {
            "loaded": self.loaded,
            "device": str(self.device),
            "bert_a_loaded": self.bert_a_model is not None,
            "bert_b_loaded": self.bert_b_model is not None,
            "bert_a_categories": len(self.bert_a_id2label),
            "bert_b_intents": len(self.bert_b_id2label),
            "bert_a_id2label": self.bert_a_id2label,
            "bert_b_id2label": self.bert_b_id2label
        }


# Global instance
_classification_service = None

def get_classification_service() -> ClassificationService:
    """Get the global classification service instance."""
    global _classification_service
    if _classification_service is None:
        _classification_service = ClassificationService()
    return _classification_service 