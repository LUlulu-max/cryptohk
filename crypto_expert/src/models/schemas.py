from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class QuestionType(str, Enum):
    """Enum for question classification types."""
    SET_A = "1"  # Standardized answers (use BERT B + data file)
    SET_B = "2"  # Fixed message (human response required)
    SET_C = "3"  # Ignore (no response, silent processing)
    SET_D = "4"  # RAG + LLM (current workflow)


class ClassificationResult(BaseModel):
    """Result of question classification."""
    question_type: QuestionType
    confidence: float = Field(..., ge=0.0, le=1.0)
    bert_a_label: Optional[str] = None
    bert_b_label: Optional[str] = None
    bert_b_confidence: Optional[float] = None


class ChatMessage(BaseModel):
    role: str = Field(..., description="Either 'user' or 'assistant'")
    content: str = Field(..., min_length=1)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    reformulated_content: Optional[str] = Field(default=None, description="Reformulated version of user query")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    user_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    sources: List[str] = []
    confidence: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    user_id: Optional[str] = None
    conversation_id: Optional[str] = Field(default=None, description="Conversation ID for tracking chat history")
    reformulated_query: Optional[str] = Field(default=None, description="Reformulated version of the original query")
    classification: Optional[ClassificationResult] = Field(default=None, description="Classification result for the question")
    response_type: Optional[str] = Field(default=None, description="Type of response: standard, fixed, ignored, or rag")
    image_url: Optional[str] = Field(default=None, description="Optional image URL to render alongside the response")


class Document(BaseModel):
    content: str
    metadata: Dict[str, Any]
    source: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class IngestRequest(BaseModel):
    file_path: str
    document_type: str = "pdf"
    metadata: Optional[Dict[str, Any]] = None


class IngestResponse(BaseModel):
    message: str
    documents_processed: int
    chunks_created: int
    success: bool


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    services: Dict[str, bool]
    version: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
