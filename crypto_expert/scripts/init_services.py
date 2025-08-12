#!/usr/bin/env python3
"""
Service initialization script for Docker Compose startup.
This script initializes DynamoDB tables and other required services.
"""

import asyncio
import logging
import time
import os
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Set up basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def init_dynamodb() -> Dict[str, Any]:
    """Initialize DynamoDB tables."""
    try:
        from src.services.dynamodb_service import DynamoDBService
        
        logger.info("Initializing DynamoDB service...")
        
        # Wait for DynamoDB to be ready
        max_retries = 10
        for i in range(max_retries):
            try:
                service = DynamoDBService()
                service.ensure_table_exists()
                logger.info("DynamoDB table initialized successfully")
                return {"status": "success", "service": "dynamodb"}
            except Exception as e:
                if i < max_retries - 1:
                    logger.info(f"DynamoDB not ready yet, retrying in 2 seconds... ({i+1}/{max_retries})")
                    await asyncio.sleep(1)
                else:
                    logger.error(f"Failed to initialize DynamoDB after {max_retries} attempts: {e}")
                    return {"status": "error", "service": "dynamodb", "error": str(e)}
                    
    except Exception as e:
        logger.error(f"Failed to initialize DynamoDB: {e}")
        return {"status": "error", "service": "dynamodb", "error": str(e)}

async def wait_for_ollama() -> Dict[str, Any]:
    """Wait for Ollama service to be ready."""
    try:
        import httpx
        logger.info("Waiting for Ollama service...")
        
        max_retries = 60  # 2 minutes
        for i in range(max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.get(f"{os.getenv('OLLAMA_BASE_URL', 'http://ollama:11434')}/api/version", timeout=5.0)
                    if response.status_code == 200:
                        logger.info("Ollama service is ready")
                        return {"status": "success", "service": "ollama"}
            except Exception:
                pass
                
            if i < max_retries - 1:
                logger.info(f"Ollama not ready yet, retrying in 2 seconds... ({i+1}/{max_retries})")
                await asyncio.sleep(2)
            else:
                logger.warning("Ollama service not ready after maximum retries")
                return {"status": "warning", "service": "ollama", "error": "timeout"}
                
    except Exception as e:
        logger.error(f"Failed to check Ollama: {e}")
        return {"status": "error", "service": "ollama", "error": str(e)}

async def wait_for_chromadb() -> Dict[str, Any]:
    """Wait for ChromaDB service to be ready."""
    try:
        import httpx
        logger.info("Waiting for ChromaDB service...")
        
        max_retries = 30
        chroma_url = f"http://{os.getenv('CHROMA_HOST', 'chromadb')}:{os.getenv('CHROMA_PORT', '8000')}/api/v1/heartbeat"
        
        for i in range(max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.get(chroma_url, timeout=5.0)
                    # ChromaDB v2 API returns 410 for v1 endpoints, which means it's working
                    if response.status_code in [200, 410]:
                        logger.info("ChromaDB service is ready")
                        return {"status": "success", "service": "chromadb"}
            except Exception:
                pass
                
            if i < max_retries - 1:
                logger.info(f"ChromaDB not ready yet, retrying in 2 seconds... ({i+1}/{max_retries})")
                await asyncio.sleep(2)
            else:
                logger.warning("ChromaDB service not ready after maximum retries")
                return {"status": "warning", "service": "chromadb", "error": "timeout"}
                
    except Exception as e:
        logger.error(f"Failed to check ChromaDB: {e}")
        return {"status": "error", "service": "chromadb", "error": str(e)}

async def main():
    """Main initialization function."""
    logger.info("Starting service initialization...")
    
    # Check if external services should be skipped
    skip_external = os.getenv('SKIP_EXTERNAL_SERVICES', 'false').lower() == 'true'
    
    if skip_external:
        logger.info("Skipping external service initialization (SKIP_EXTERNAL_SERVICES=true)")
        logger.info("✅ Service initialization completed in standalone mode")
        return True
    
    # Initialize services
    results = await asyncio.gather(
        wait_for_chromadb(),
        wait_for_ollama(),
        init_dynamodb(),
        return_exceptions=True
    )
    
    # Log results
    success_count = 0
    for result in results:
        if isinstance(result, dict):
            service = result.get("service", "unknown")
            status = result.get("status", "unknown")
            if status == "success":
                success_count += 1
                logger.info(f"✅ {service}: {status}")
            elif status == "warning":
                logger.warning(f"⚠️  {service}: {status} - {result.get('error', '')}")
            else:
                logger.error(f"❌ {service}: {status} - {result.get('error', '')}")
        else:
            logger.error(f"❌ Unexpected error: {result}")
    
    logger.info(f"Service initialization completed: {success_count}/{len(results)} services ready")
    
    if success_count >= 2:  # At least 2 out of 3 services should be ready
        logger.info("Minimum services are ready, proceeding with startup")
        return True
    else:
        logger.error("Not enough services are ready, startup may fail")
        return False

if __name__ == "__main__":
    asyncio.run(main())
