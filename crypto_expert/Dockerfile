FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy application code
COPY . .

# Make startup script executable
RUN chmod +x scripts/start.sh

# Create necessary directories
RUN mkdir -p /app/data/chroma_db
RUN mkdir -p /app/logs

# Expose the port
EXPOSE 8001

# Command to run the application with initialization
CMD ["./scripts/start.sh"]