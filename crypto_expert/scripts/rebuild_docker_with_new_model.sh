#!/bin/bash
# 重构Docker容器以使用新训练的BERT A模型

echo "=== Docker重构脚本 - 使用新训练的BERT A模型 ==="

# 检查当前目录
if [ ! -f "docker-compose.yml" ]; then
    echo "错误：请在包含docker-compose.yml的目录中运行此脚本"
    exit 1
fi

# 停止现有容器
echo "1. 停止现有Docker容器..."
docker-compose down --remove-orphans

# 清理Docker缓存（可选）
echo "2. 清理Docker构建缓存..."
docker system prune -f

# 检查BERT模型文件
echo "3. 检查BERT模型文件..."
BERT_A_MODEL_PATH="./bert_finetuned_A/classification_model/final"
BERT_B_MODEL_PATH="./bert_finetuned_B/classification_model/final"

if [ ! -d "$BERT_A_MODEL_PATH" ]; then
    echo "错误：BERT A模型路径不存在: $BERT_A_MODEL_PATH"
    exit 1
fi

if [ ! -f "$BERT_A_MODEL_PATH/config.json" ]; then
    echo "错误：BERT A模型配置文件不存在: $BERT_A_MODEL_PATH/config.json"
    exit 1
fi

if [ ! -f "$BERT_A_MODEL_PATH/model.safetensors" ]; then
    echo "错误：BERT A模型文件不存在: $BERT_A_MODEL_PATH/model.safetensors"
    exit 1
fi

echo "✓ BERT A模型文件检查通过"

if [ -d "$BERT_B_MODEL_PATH" ] && [ -f "$BERT_B_MODEL_PATH/config.json" ]; then
    echo "✓ BERT B模型文件检查通过"
else
    echo "⚠ BERT B模型不存在，将使用默认配置"
fi

# 显示模型文件大小
echo "4. 模型文件信息:"
if [ -f "$BERT_A_MODEL_PATH/model.safetensors" ]; then
    BERT_A_SIZE=$(du -h "$BERT_A_MODEL_PATH/model.safetensors" | cut -f1)
    echo "  BERT A模型大小: $BERT_A_SIZE"
fi

if [ -f "$BERT_B_MODEL_PATH/model.safetensors" ]; then
    BERT_B_SIZE=$(du -h "$BERT_B_MODEL_PATH/model.safetensors" | cut -f1)
    echo "  BERT B模型大小: $BERT_B_SIZE"
fi

# 检查训练结果文件
echo "5. 检查训练结果..."
if [ -f "$BERT_A_MODEL_PATH/../training_results.json" ]; then
    echo "✓ BERT A训练结果文件存在"
    # 显示训练准确率
    ACCURACY=$(python3 -c "
import json
try:
    with open('$BERT_A_MODEL_PATH/../training_results.json', 'r') as f:
        data = json.load(f)
    print(f'准确率: {data.get(\"accuracy\", \"未知\")}')
    print(f'F1分数: {data.get(\"f1_macro\", \"未知\")}')
except:
    print('无法读取训练结果')
" 2>/dev/null)
    echo "  $ACCURACY"
else
    echo "⚠ BERT A训练结果文件不存在"
fi

# 重新构建镜像
echo "6. 重新构建Docker镜像..."
docker-compose build --no-cache crypto_expert

if [ $? -ne 0 ]; then
    echo "错误：Docker镜像构建失败"
    exit 1
fi

echo "✓ Docker镜像构建成功"

# 启动服务
echo "7. 启动Docker服务..."
docker-compose up -d

if [ $? -ne 0 ]; then
    echo "错误：Docker服务启动失败"
    exit 1
fi

echo "✓ Docker服务启动成功"

# 等待服务初始化
echo "8. 等待服务初始化..."
sleep 10

# 检查服务状态
echo "9. 检查服务状态..."
docker-compose ps

# 检查健康状态
echo "10. 检查API健康状态..."
MAX_RETRIES=12
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -s http://localhost:8001/api/v1/health > /dev/null 2>&1; then
        echo "✓ API服务健康检查通过"
        break
    else
        echo "等待API服务启动... ($((RETRY_COUNT + 1))/$MAX_RETRIES)"
        sleep 5
        RETRY_COUNT=$((RETRY_COUNT + 1))
    fi
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo "⚠ API服务健康检查超时，请检查日志"
    echo "查看日志命令: docker-compose logs crypto_expert"
else
    # 测试BERT模型加载
    echo "11. 测试BERT模型加载..."
    CLASSIFICATION_TEST=$(curl -s -X POST http://localhost:8001/api/v1/chat \
        -H "Content-Type: application/json" \
        -d '{"message": "测试分类", "user_id": "test", "conversation_id": "test"}' | \
        python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    if 'classification' in data:
        print('✓ BERT分类功能正常')
        print(f'  分类结果: {data[\"classification\"].get(\"question_type\", \"未知\")}')
        print(f'  置信度: {data[\"classification\"].get(\"confidence\", \"未知\")}')
    else:
        print('⚠ 分类信息缺失')
except:
    print('⚠ 分类测试失败')
" 2>/dev/null)
    echo "$CLASSIFICATION_TEST"
fi

echo ""
echo "=== Docker重构完成 ==="
echo "服务地址:"
echo "  - API服务: http://localhost:8001"
echo "  - ChromaDB: http://localhost:8000"
echo "  - DynamoDB: http://localhost:8002"
echo "  - 网页聊天: file://$(pwd)/crypto_chat/index.html"
echo ""
echo "常用命令:"
echo "  - 查看日志: docker-compose logs crypto_expert"
echo "  - 停止服务: docker-compose down"
echo "  - 重启服务: docker-compose restart crypto_expert"
echo "  - 进入容器: docker-compose exec crypto_expert bash"
