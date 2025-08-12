#!/bin/bash
set -e

echo "🚀 Starting Crypto Expert RAG API with service initialization..."

# Add the app directory to Python path
export PYTHONPATH="/app:$PYTHONPATH"

# Wait a moment for other services to start
echo "⏳ Waiting for dependent services to start..."
sleep 5

# Run service initialization
echo "🔧 Initializing services..."
python scripts/init_services.py

# Check if initialization was successful
if [ $? -eq 0 ]; then
    echo "✅ Service initialization completed successfully"
else
    echo "⚠️  Service initialization completed with warnings, proceeding anyway..."
fi

echo "🌐 Starting FastAPI server..."
exec uvicorn src.api.main:app --host 0.0.0.0 --port 8001
