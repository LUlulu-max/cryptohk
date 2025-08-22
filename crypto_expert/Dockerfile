FROM python:3.11-slim

# Set locale and encoding for Chinese character support
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV PYTHONIOENCODING=utf-8
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies including Chinese font support
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    locales \
    fonts-noto-cjk \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# Generate locale with Chinese support
RUN sed -i '/en_US.UTF-8/s/^# //g' /etc/locale.gen && \
    sed -i '/zh_CN.UTF-8/s/^# //g' /etc/locale.gen && \
    locale-gen

# Copy requirements first to leverage Docker cache
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy application code
COPY . .

# Make startup script executable
RUN chmod +x scripts/start.sh

# Create necessary directories with proper permissions
RUN mkdir -p /app/data/chroma_db
RUN mkdir -p /app/logs
RUN mkdir -p /app/cache/huggingface

# Set proper permissions
RUN chmod -R 755 /app/logs
RUN chmod -R 755 /app/data
RUN chmod -R 755 /app/cache

# Expose the port
EXPOSE 8001

# Command to run the application with initialization
CMD ["./scripts/start.sh"]