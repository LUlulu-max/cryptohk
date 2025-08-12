# Crypto Expert RAG API - Docker Compose Setup

This setup allows you to run the entire Crypto Expert RAG chatbot stack with a single command.

## Quick Start

1. **Start the entire stack:**
   ```bash
   docker-compose up --build
   ```

2. **Test the stack (in a new terminal):**
   ```bash
   python test_stack.py
   ```

3. **Access the API:**
   - API Documentation: http://localhost:8001/docs
   - API Health: http://localhost:8001/api/v1/health
   - Chat Endpoint: http://localhost:8001/api/v1/chat

## Services

The stack includes these services:

| Service | Port | Description |
|---------|------|-------------|
| **crypto_expert** | 8001 | Main FastAPI application |
| **chromadb** | 8000 | Vector database for RAG |
| **ollama** | - | LLM service (internal) |
| **dynamodb-local** | 8002 | Chat history storage |

## Service Dependencies

- **crypto_expert** waits for all other services to be ready
- **ollama** includes health checks to ensure proper startup
- **chromadb** and **dynamodb-local** start independently

## Configuration

All configuration is in `config/.env`. Key settings:

```env
# Services use Docker service names for internal communication
OLLAMA_BASE_URL=http://ollama:11434
CHROMA_HOST=chromadb
DYNAMODB_ENDPOINT_URL=http://dynamodb-local:8000
```

## Testing Endpoints

### Health Check
```bash
curl http://localhost:8001/api/v1/health
```

### Chat (requires Ollama model)
```bash
curl -X POST http://localhost:8001/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is Bitcoin?", "conversation_id": "test"}'
```

### Save Conversation
```bash
curl -X POST http://localhost:8001/api/v1/conversations/save \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "test-123",
    "user_id": "user-1",
    "messages": [
      {"role": "user", "content": "Hello", "timestamp": "2024-01-01T12:00:00"},
      {"role": "assistant", "content": "Hi there!", "timestamp": "2024-01-01T12:00:01"}
    ]
  }'
```

## Ollama Model Setup

The Ollama service starts automatically, but you may need to pull the model:

```bash
# Enter the ollama container
docker-compose exec ollama bash

# Pull the model
ollama pull gemma3:latest
```

Or uncomment the model auto-pull in `docker-compose.yml`.

## Logs and Debugging

```bash
# View all logs
docker-compose logs

# View specific service logs
docker-compose logs crypto_expert
docker-compose logs ollama

# Follow logs in real-time
docker-compose logs -f crypto_expert
```

## Stopping

```bash
# Stop all services
docker-compose down

# Stop and remove volumes (clears data)
docker-compose down -v
```

## Troubleshooting

1. **Port conflicts:** Make sure ports 8000, 8001, and 8002 are available
2. **Ollama model not found:** Run `ollama pull gemma3:latest` in the ollama container
3. **Services not ready:** Wait a few minutes for all services to initialize
4. **Out of memory:** Increase Docker memory allocation for large embedding models

## Development

For development with auto-reload:

```bash
# Override the command in docker-compose.override.yml
# Or run locally with:
uvicorn src.api.main:app --host 0.0.0.0 --port 8001 --reload
```
