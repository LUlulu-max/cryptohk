from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import time
from contextlib import asynccontextmanager

from .routes import chat, ingestion
from .auth import setup_rate_limiting
from src.utils.logging import setup_logging, get_logger
from src.models.schemas import HealthResponse, ErrorResponse
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Setup logging
setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    logger.info("Starting Crypto Expert RAG API")
    
    # Initialize services here if needed
    try:
        # Test connections
        from src.rag.core import RAGSystem
        rag_system = RAGSystem()
        health = rag_system.health_check()
        
        if health.get("overall"):
            logger.info("All services initialized successfully")
        else:
            logger.warning("Some services may not be available", health=health)
    except Exception as e:
        logger.error("Failed to initialize services", error=str(e))
    
    yield
    
    # Shutdown
    logger.info("Shutting down Crypto Expert RAG API")


# Create FastAPI app
app = FastAPI(
    title=os.getenv("API_TITLE", "Crypto Expert RAG API"),
    version=os.getenv("API_VERSION", "1.0.0"),
    description="A production-grade cryptocurrency domain expert chatbot using RAG",
    lifespan=lifespan,
    docs_url="/docs" if os.getenv("API_DEBUG", "false").lower() == "true" else None,
    redoc_url="/redoc" if os.getenv("API_DEBUG", "false").lower() == "true" else None
)

# Mount static files for serving assets (images, etc.)
static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "crypto_chat", "assets"))
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Setup middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup rate limiting
setup_rate_limiting(app)

# Request middleware for logging
@app.middleware("http")
async def request_middleware(request: Request, call_next):
    """Middleware for request logging."""
    start_time = time.time()
    
    try:
        response = await call_next(request)
        
        # Log request
        duration = time.time() - start_time
        logger.info(
            "Request processed",
            method=request.method,
            url=str(request.url),
            status_code=response.status_code,
            duration=duration
        )
        
        return response
        
    except Exception as e:
        duration = time.time() - start_time
        logger.error(
            "Request failed",
            method=request.method,
            url=str(request.url),
            error=str(e),
            duration=duration
        )
        raise


# Include routers
app.include_router(chat.router)
app.include_router(ingestion.router)

# Import and include history router if DynamoDB is enabled
try:
    from .routes import history
    app.include_router(history.router)
except ImportError:
    logger.warning("History router not available - DynamoDB dependencies may be missing")



# Health endpoint
@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        from src.rag.core import RAGSystem
        logger.info('Performing health check for RAG system')
        rag_system = RAGSystem()
        logger.info('RAG system initialized successfully')
        # Check service health
        health_status = rag_system.health_check()
        logger.info('RAG Health check completed')
        services = {
            "api": True,
            "llm": health_status.get("llm", False),
            "vector_store": health_status.get("retriever", False),
            "overall": health_status.get("overall", False)
        }
        
        status = "healthy" if services["overall"] else "degraded"
        
        return HealthResponse(
            status=status,
            services=services,
            version=os.getenv("API_VERSION", "1.0.0")
        )
    except Exception as e:
        logger.error("Health check failed", error=str(e))
        return HealthResponse(
            status="unhealthy",
            services={"api": False, "error": str(e)},
            version=os.getenv("API_VERSION", "1.0.0")
        )


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": os.getenv("API_TITLE", "Crypto Expert RAG API"),
        "version": os.getenv("API_VERSION", "1.0.0"),
        "description": "Crypto Expert RAG Chatbot API",
        "endpoints": {
            "chat": "/api/v1/chat",
            "health": "/api/v1/health",
            "docs": "/docs" if os.getenv("API_DEBUG", "false").lower() == "true" else "disabled"
        }
    }


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(
        "Unhandled exception",
        method=request.method,
        url=str(request.url),
        error=str(exc),
        exc_info=True
    )
    
    return ErrorResponse(
        error="Internal server error",
        detail="An unexpected error occurred"
    )
