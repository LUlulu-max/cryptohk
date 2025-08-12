from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings as ChromaSettings
import os
from pathlib import Path

from src.models.schemas import Document
from src.utils.text_processing import chunk_text

# Load environment variables
from dotenv import load_dotenv
load_dotenv("config/.env")


class EmbeddingModel:
    """Wrapper for embedding model."""
    
    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
        self.device = device or os.getenv("EMBEDDING_DEVICE", "cpu")
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the embedding model."""
        try:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
            print(f"Loaded embedding model: {self.model_name} on {self.device}")
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            raise
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        if not self.model:
            raise RuntimeError("Embedding model not loaded")
        
        # Process in batches to avoid memory issues
        batch_size = int(os.getenv("MAX_EMBEDDING_BATCH_SIZE", "32"))
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch,
                convert_to_tensor=False,
                show_progress_bar=False
            )
            embeddings.extend(batch_embeddings.tolist())
        
        return embeddings
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        return self.embed_texts([text])[0]


class VectorStore:
    """ChromaDB vector store wrapper."""
    
    def __init__(self):
        self.client = None
        self.collection = None
        self.embedding_model = EmbeddingModel()
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client."""
        try:
            # Set telemetry environment variable before importing/using ChromaDB
            os.environ["ANONYMIZED_TELEMETRY"] = os.getenv("ANONYMIZED_TELEMETRY", "false")
            
            if os.getenv("CHROMA_USE_LOCAL", "false").lower() == "true":
                # Use local file-based storage (SIMPLIFIED)
                persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
                Path(persist_dir).mkdir(parents=True, exist_ok=True)
                
                self.client = chromadb.PersistentClient(
                    path=persist_dir
                )
                print(f"Using local ChromaDB at: {persist_dir}")
            else:
                # Use HTTP client for containerized setup (DISABLED for testing)
                chroma_host = os.getenv("CHROMA_HOST", "chromadb")
                chroma_port = int(os.getenv("CHROMA_PORT", "8000"))
                self.client = chromadb.HttpClient(
                    host=chroma_host,
                    port=chroma_port
                )
                print(f"Using HTTP ChromaDB at: {chroma_host}:{chroma_port}")
            
            # Get or create collection
            collection_name = os.getenv("CHROMA_COLLECTION_NAME", "crypto_knowledge")
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"description": "Crypto knowledge base"}
            )
            
            print(f"Connected to ChromaDB collection: {collection_name}")
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            raise
    
    def add_documents(self, documents: List[Document]) -> int:
        """Add documents to the vector store."""
        if not documents:
            return 0
        
        # Chunk documents
        chunks = []
        metadatas = []
        ids = []
        
        for doc_idx, document in enumerate(documents):
            doc_chunks = chunk_text(document.content)
            
            for chunk_idx, chunk in enumerate(doc_chunks):
                chunk_id = f"{doc_idx}_{chunk_idx}_{hash(chunk) % 100000}"
                chunks.append(chunk)
                
                # Prepare metadata
                metadata = document.metadata.copy()
                metadata.update({
                    "source": document.source,
                    "chunk_index": chunk_idx,
                    "total_chunks": len(doc_chunks),
                    "timestamp": document.timestamp.isoformat()
                })
                metadatas.append(metadata)
                ids.append(chunk_id)
        
        # Generate embeddings
        embeddings = self.embedding_model.embed_texts(chunks)
        
        # Add to collection
        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
            ids=ids
        )
        
        return len(chunks)
    
    def search(self, query: str, n_results: int = None) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        if n_results is None:
            n_results = int(os.getenv("MAX_RETRIEVED_DOCS", "5"))
        
        # Generate query embedding
        query_embedding = self.embedding_model.embed_text(query)
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i, document in enumerate(results['documents'][0]):
                formatted_results.append({
                    "content": document,
                    "metadata": results['metadatas'][0][i],
                    "score": 1 - results['distances'][0][i]  # Convert distance to similarity
                })
        
        return formatted_results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            count = self.collection.count()
            collection_name = os.getenv("CHROMA_COLLECTION_NAME", "crypto_knowledge")
            return {
                "total_documents": count,
                "collection_name": collection_name
            }
        except Exception as e:
            return {"error": str(e)}
    
    def delete_collection(self):
        """Delete the collection (use with caution)."""
        try:
            collection_name = os.getenv("CHROMA_COLLECTION_NAME", "crypto_knowledge")
            self.client.delete_collection(collection_name)
            print(f"Deleted collection: {collection_name}")
        except Exception as e:
            print(f"Error deleting collection: {e}")
