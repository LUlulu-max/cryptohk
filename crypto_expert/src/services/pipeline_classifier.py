import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Tuple, Dict, Any
import os
import logging as logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Set up basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PipelineClassifier:
    """Streamlined classification component based on inference pipeline for RAG integration."""
    
    def __init__(self):
        """Initialize the pipeline classifier with BERT models."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Model paths
        self.bert_a_path = os.path.join(
            os.path.dirname(__file__), '..', '..', 
            'bert_finetuned_A', 'classification_model', 'final'
        )
        self.bert_b_path = os.path.join(
            os.path.dirname(__file__), '..', '..', 
            'bert_finetuned_B', 'classification_model', 'final'
        )
        
        # 4-class label mapping (BERT A)
        self.class_4_mapping = {
            0: "general_inquiry",      # General inquiry - call BERT_B for detailed classification
            1: "trading_service",      # Trading service - call BERT_B for detailed classification  
            2: "unrelated_questions",  # Unrelated questions - no response
            3: "basic_crypto_knowledge" # Basic crypto knowledge - use RAG retrieval
        }
        
        # 30-class label mapping (BERT B) - only for categories 0 and 1
        self.class_30_mapping = {
            # Non-trading related (categories 0-25)
            0: "phone_call",
            1: "usdt_cleanliness_verification", 
            2: "usdt_source_verification",
            3: "stablecoin_ordinance_impact",
            4: "wallet_seed_phrase_management",
            5: "tainted_usdt_handling",
            6: "crypto_interest",
            7: "wallet_transfer_guidance",
            8: "account_opening_procedure",
            9: "wallet_type_comparison",
            10: "24h_store_address",
            11: "branch_locations_hours",
            12: "purchase_limit_clarification",
            13: "min_deposit_clarification",
            14: "specific_coin_availability",
            15: "transaction_fee",
            16: "crypto_transaction_inquiry",
            17: "deposit_source_clarification",
            18: "deposit_withdrawal_services",
            19: "online_bank_transfer_inquiry",
            20: "trading_process",
            21: "wallet_setup",
            22: "payment_inquiry",
            23: "group_chat",
            24: "cold_wallet_type_price",
            25: "network_support",
            
            # Trading related (categories 26-29)
            26: "rate_inquiry",
            27: "exchange_details", 
            28: "reservation_requirement",
            29: "make_reservation"
        }
        
        # Load models
        self._load_models()
    
    def _load_models(self):
        """Load BERT models for classification."""
        try:
            logger.info("Loading BERT_A model (4-class classification)...")
            self.tokenizer_a = AutoTokenizer.from_pretrained(self.bert_a_path)
            self.model_a = AutoModelForSequenceClassification.from_pretrained(self.bert_a_path)
            
            logger.info("Loading BERT_B model (30-class classification)...")
            self.tokenizer_b = AutoTokenizer.from_pretrained(self.bert_b_path)
            self.model_b = AutoModelForSequenceClassification.from_pretrained(self.bert_b_path)
            
            # Set device and evaluation mode
            self.model_a.to(self.device)
            self.model_b.to(self.device)
            self.model_a.eval()
            self.model_b.eval()
            
            logger.info(f"Models loaded successfully, using device: {self.device}")
            
        except Exception as e:
            logger.error(f"Model loading failed: {e}")
            raise
    
    def predict_4class(self, text: str) -> Tuple[int, float, str]:
        """Use BERT_A for 4-class prediction."""
        try:
            inputs = self.tokenizer_a(
                text, 
                truncation=True, 
                padding=True, 
                max_length=512, 
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model_a(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
            
            label_name = self.class_4_mapping.get(predicted_class, "unknown")
            return predicted_class, confidence, label_name
            
        except Exception as e:
            logger.error(f"4-class prediction failed: {e}")
            return 3, 0.0, "basic_crypto_knowledge"  # Default to RAG on error
    
    def predict_30class(self, text: str) -> Tuple[int, float, str]:
        """Use BERT_B for 30-class prediction (only for categories 0 and 1)."""
        try:
            inputs = self.tokenizer_b(
                text, 
                truncation=True, 
                padding=True, 
                max_length=512, 
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model_b(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
            
            label_name = self.class_30_mapping.get(predicted_class, "unknown")
            return predicted_class, confidence, label_name
            
        except Exception as e:
            logger.error(f"30-class prediction failed: {e}")
            return 0, 0.0, "phone_call"
    
    def classify_message(self, text: str) -> Dict[str, Any]:
        """
        Main classification method that determines routing strategy.
        
        Returns:
            Dict containing classification results and routing decision
        """
        try:
            logger.info(f"Starting classification for text: {text[:100]}...")
            
            # Step 1: 4-class classification
            class_4, conf_4, label_4 = self.predict_4class(text)
            logger.info(f"4-class result: {label_4} (confidence: {conf_4:.3f})")
            
            result = {
                "input_text": text,
                "bert_a_4class": {
                    "class_id": class_4,
                    "class_name": label_4,
                    "confidence": conf_4
                },
                "routing_decision": None,
                "bert_b_30class": None
            }
            
            # Determine routing based on 4-class result
            if class_4 == 0 or class_4 == 1:
                # Categories 0 or 1: Use BERT_B for detailed classification
                logger.info("Calling BERT_B for detailed classification...")
                class_30, conf_30, label_30 = self.predict_30class(text)
                
                result["bert_b_30class"] = {
                    "class_id": class_30,
                    "class_name": label_30,
                    "confidence": conf_30
                }
                result["routing_decision"] = "standard_answer"
                result["pipeline_confidence"] = (conf_4 + conf_30) / 2
                
            elif class_4 == 2:
                # Category 2: No response
                result["routing_decision"] = "no_response"
                result["pipeline_confidence"] = conf_4
                
            elif class_4 == 3:
                # Category 3: Use RAG retrieval (this is the key change)
                result["routing_decision"] = "rag_retrieval"
                result["pipeline_confidence"] = conf_4
                
            else:
                # Unknown category - default to RAG
                logger.warning(f"Unknown 4-class result: {class_4}, defaulting to RAG")
                result["routing_decision"] = "rag_retrieval"
                result["pipeline_confidence"] = conf_4
            
            logger.info(f"Classification completed. Routing decision: {result['routing_decision']}")
            return result
            
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            # Default to RAG on error
            return {
                "input_text": text,
                "bert_a_4class": {
                    "class_id": 3,
                    "class_name": "basic_crypto_knowledge", 
                    "confidence": 0.0
                },
                "routing_decision": "rag_retrieval",
                "pipeline_confidence": 0.0,
                "error": str(e)
            }


# Global instance
_pipeline_classifier = None

def get_pipeline_classifier() -> PipelineClassifier:
    """Get the global pipeline classifier instance."""
    global _pipeline_classifier
    if _pipeline_classifier is None:
        _pipeline_classifier = PipelineClassifier()
    return _pipeline_classifier