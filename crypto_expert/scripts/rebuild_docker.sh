#!/bin/bash

echo "🐳 重新构建加密货币专家Docker系统"
echo "=================================="

# 切换到项目目录
cd "$(dirname "$0")/.."

echo "🛑 停止现有容器..."
docker-compose down

echo "🧹 清理旧镜像和缓存..."
docker system prune -f
docker-compose build --no-cache

echo "🚀 启动新的容器..."
docker-compose up -d

echo "📊 检查容器状态..."
docker-compose ps

echo "📋 等待服务启动..."
sleep 30

echo "🔍 检查健康状态..."
echo "ChromaDB健康检查:"
curl -s http://localhost:8000/api/v1/heartbeat || echo "ChromaDB尚未就绪"

echo -e "\nOllama健康检查:"
curl -s http://localhost:11434/api/tags || echo "Ollama尚未就绪"

echo -e "\n加密货币专家API健康检查:"
curl -s http://localhost:8001/health || echo "API尚未就绪"

echo -e "\n📚 服务地址:"
echo "  - 加密货币专家API: http://localhost:8001"
echo "  - API文档: http://localhost:8001/docs"
echo "  - ChromaDB: http://localhost:8000"
echo "  - DynamoDB Local: http://localhost:8002"

echo -e "\n🔧 有用的命令:"
echo "  查看日志: docker-compose logs -f crypto_expert"
echo "  进入容器: docker-compose exec crypto_expert bash"
echo "  停止服务: docker-compose down"
echo "  重启服务: docker-compose restart"

echo -e "\n✅ Docker构建完成！"
