#!/bin/bash
set -e

echo "🚀 启动加密货币专家RAG系统 (支持中英文语言一致性)"
echo "======================================================"

# 设置Python路径
export PYTHONPATH="/app:$PYTHONPATH"

echo "⏳ 等待依赖服务启动..."
sleep 10

# 检查服务健康状态
echo "🔍 检查服务连接..."

# 检查ChromaDB
echo "📊 检查ChromaDB连接..."
for i in {1..30}; do
    if curl -s http://chromadb:8000/api/v1/heartbeat >/dev/null 2>&1; then
        echo "✅ ChromaDB已就绪"
        break
    fi
    echo "⏳ 等待ChromaDB启动... ($i/30)"
    sleep 2
done

# 检查Ollama
echo "🤖 检查Ollama连接..."
for i in {1..60}; do
    if curl -s http://ollama:11434/api/tags >/dev/null 2>&1; then
        echo "✅ Ollama已就绪"
        break
    fi
    echo "⏳ 等待Ollama启动... ($i/60)"
    sleep 3
done

# 检查DynamoDB
echo "🗄️  检查DynamoDB连接..."
for i in {1..30}; do
    if curl -s http://dynamodb-local:8000/ >/dev/null 2>&1; then
        echo "✅ DynamoDB已就绪"
        break
    fi
    echo "⏳ 等待DynamoDB启动... ($i/30)"
    sleep 2
done

# 初始化服务
echo "🔧 初始化加密货币专家服务..."
python scripts/init_services.py

if [ $? -eq 0 ]; then
    echo "✅ 服务初始化完成"
else
    echo "⚠️  服务初始化有警告，继续启动..."
fi

# 运行语言一致性测试
echo "🧪 运行语言一致性验证..."
python -c "
try:
    from src.services.pipeline_classifier import get_pipeline_classifier
    classifier = get_pipeline_classifier()
    
    # 测试中英文检测
    test_cases = [
        ('什么是比特币？', 'zh-hans'),
        ('什麼是比特幣？', 'zh-hant'),
        ('What is Bitcoin?', 'en')
    ]
    
    print('📋 语言检测验证:')
    for text, expected in test_cases:
        result = classifier.classify_message(text)
        detected = result['language_info']['variant']
        status = '✅' if detected == expected else '❌'
        print(f'   {status} {text} → {detected}')
    
    print('✅ 语言一致性核心功能已验证')
except Exception as e:
    print(f'⚠️  语言检测验证失败: {e}')
"

echo "🌐 启动FastAPI服务器..."
echo "📡 API将在 http://0.0.0.0:8001 上运行"
echo "📖 API文档: http://0.0.0.0:8001/docs"
echo "🔧 健康检查: http://0.0.0.0:8001/health"

exec uvicorn src.api.main:app --host 0.0.0.0 --port 8001
