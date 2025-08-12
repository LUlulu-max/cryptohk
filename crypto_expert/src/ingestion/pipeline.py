from typing import List, Iterator
from pathlib import Path

from .loaders import DirectoryLoader
from .embeddings import VectorStore
from src.models.schemas import Document, IngestResponse


class IngestionPipeline:
    """Main ingestion pipeline for processing documents."""
    
    def __init__(self):
        self.loader = DirectoryLoader()
        self.vector_store = VectorStore()
    
    def ingest_directory(self, directory_path: str, metadata: dict = None) -> IngestResponse:
        """Ingest all documents from a directory."""
        try:
            # Load documents
            documents = list(self.loader.load(directory_path))
            
            if not documents:
                return IngestResponse(
                    message="No documents found to ingest",
                    documents_processed=0,
                    chunks_created=0,
                    success=False
                )
            
            # Add metadata if provided
            if metadata:
                for doc in documents:
                    doc.metadata.update(metadata)
            
            # Add to vector store
            chunks_created = self.vector_store.add_documents(documents)
            
            return IngestResponse(
                message=f"Successfully ingested {len(documents)} documents",
                documents_processed=len(documents),
                chunks_created=chunks_created,
                success=True
            )
            
        except Exception as e:
            return IngestResponse(
                message=f"Error during ingestion: {str(e)}",
                documents_processed=0,
                chunks_created=0,
                success=False
            )
    
    def ingest_file(self, file_path: str, metadata: dict = None) -> IngestResponse:
        """Ingest a single file."""
        try:
            # Load document
            documents = list(self.loader.load_file(file_path))
            
            if not documents:
                return IngestResponse(
                    message="No content found in file",
                    documents_processed=0,
                    chunks_created=0,
                    success=False
                )
            
            # Add metadata if provided
            if metadata:
                for doc in documents:
                    doc.metadata.update(metadata)
            
            # Add to vector store
            chunks_created = self.vector_store.add_documents(documents)
            
            return IngestResponse(
                message=f"Successfully ingested file: {Path(file_path).name}",
                documents_processed=len(documents),
                chunks_created=chunks_created,
                success=True
            )
            
        except Exception as e:
            return IngestResponse(
                message=f"Error ingesting file: {str(e)}",
                documents_processed=0,
                chunks_created=0,
                success=False
            )
    
    def get_knowledge_base_stats(self) -> dict:
        """Get statistics about the knowledge base."""
        return self.vector_store.get_collection_stats()
