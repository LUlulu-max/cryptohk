from fastapi import APIRouter, HTTPException, Depends, Request, BackgroundTasks
from typing import Dict, Any

from ..auth import limiter, RateLimitConfig
from src.models.schemas import IngestRequest, IngestResponse
from src.ingestion.pipeline import IngestionPipeline

# Initialize ingestion pipeline
ingestion_pipeline = IngestionPipeline()

router = APIRouter(prefix="/api/v1", tags=["ingestion"])


@router.post("/ingest/file", response_model=IngestResponse)
@limiter.limit("10/hour")  # More restrictive for ingestion
async def ingest_file(
    request: Request,
    ingest_request: IngestRequest,
    background_tasks: BackgroundTasks
):
    """Ingest a single file into the knowledge base."""
    try:
        # Process ingestion in background for large files
        def process_ingestion():
            return ingestion_pipeline.ingest_file(
                ingest_request.file_path,
                ingest_request.metadata
            )
        
        # For small files, process immediately
        # For large files, you might want to use background tasks
        result = process_ingestion()
        
        return result
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting file: {str(e)}"
        )


@router.post("/ingest/directory", response_model=IngestResponse)
@limiter.limit("5/hour")  # Very restrictive for directory ingestion
async def ingest_directory(
    request: Request,
    directory_path: str,
    background_tasks: BackgroundTasks,
    metadata: Dict[str, Any] = None
):
    """Ingest all files from a directory into the knowledge base."""
    try:
        def process_directory_ingestion():
            return ingestion_pipeline.ingest_directory(directory_path, metadata)
        
        # Always use background task for directory ingestion
        background_tasks.add_task(process_directory_ingestion)
        
        return IngestResponse(
            message="Directory ingestion started in background",
            documents_processed=0,
            chunks_created=0,
            success=True
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error starting directory ingestion: {str(e)}"
        )


@router.get("/ingest/stats")
async def get_ingestion_stats() -> Dict[str, Any]:
    """Get knowledge base statistics."""
    try:
        stats = ingestion_pipeline.get_knowledge_base_stats()
        return stats
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving ingestion stats: {str(e)}"
        )
