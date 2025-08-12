#!/bin/bash

echo "🚀 Starting DynamoDB Local for development..."

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker Desktop first."
    exit 1
fi

# Start only DynamoDB local service
docker-compose up dynamodb-local -d

# Wait a moment for the service to start
sleep 5

# Check if the service is running
if docker-compose ps dynamodb-local | grep -q "Up"; then
    echo "✅ DynamoDB Local is running on port 8000"
    echo ""
    echo "You can now:"
    echo "- Run 'python test_dynamodb.py' to test the setup"
    echo "- Start your main application with chat history enabled"
    echo "- Access DynamoDB admin UI at http://localhost:8002 (if installed)"
    echo ""
    echo "To stop DynamoDB Local:"
    echo "docker-compose stop dynamodb-local"
else
    echo "❌ Failed to start DynamoDB Local"
    echo "Check the logs with: docker-compose logs dynamodb-local"
    exit 1
fi
