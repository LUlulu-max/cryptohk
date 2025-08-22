# Docker重构脚本 - 使用新训练的BERT A模型
# PowerShell版本

Write-Host "=== Docker重构脚本 - 使用新训练的BERT A模型 ===" -ForegroundColor Green

# 检查当前目录
if (-not (Test-Path "docker-compose.yml")) {
    Write-Host "错误：请在包含docker-compose.yml的目录中运行此脚本" -ForegroundColor Red
    exit 1
}

# 停止现有容器
Write-Host "1. 停止现有Docker容器..." -ForegroundColor Yellow
docker-compose down --remove-orphans

# 清理Docker缓存（可选）
Write-Host "2. 清理Docker构建缓存..." -ForegroundColor Yellow
docker system prune -f

# 检查BERT模型文件
Write-Host "3. 检查BERT模型文件..." -ForegroundColor Yellow
$BERT_A_MODEL_PATH = "./bert_finetuned_A/classification_model/final"
$BERT_B_MODEL_PATH = "./bert_finetuned_B/classification_model/final"

if (-not (Test-Path $BERT_A_MODEL_PATH)) {
    Write-Host "错误：BERT A模型路径不存在: $BERT_A_MODEL_PATH" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "$BERT_A_MODEL_PATH/config.json")) {
    Write-Host "错误：BERT A模型配置文件不存在: $BERT_A_MODEL_PATH/config.json" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "$BERT_A_MODEL_PATH/model.safetensors")) {
    Write-Host "错误：BERT A模型文件不存在: $BERT_A_MODEL_PATH/model.safetensors" -ForegroundColor Red
    exit 1
}

Write-Host "✓ BERT A模型文件检查通过" -ForegroundColor Green

if ((Test-Path $BERT_B_MODEL_PATH) -and (Test-Path "$BERT_B_MODEL_PATH/config.json")) {
    Write-Host "✓ BERT B模型文件检查通过" -ForegroundColor Green
} else {
    Write-Host "⚠ BERT B模型不存在，将使用默认配置" -ForegroundColor Yellow
}

# 显示模型文件大小
Write-Host "4. 模型文件信息:" -ForegroundColor Yellow
if (Test-Path "$BERT_A_MODEL_PATH/model.safetensors") {
    $BERT_A_SIZE = [math]::Round((Get-Item "$BERT_A_MODEL_PATH/model.safetensors").length / 1MB, 2)
    Write-Host "  BERT A模型大小: ${BERT_A_SIZE}MB" -ForegroundColor Cyan
}

if (Test-Path "$BERT_B_MODEL_PATH/model.safetensors") {
    $BERT_B_SIZE = [math]::Round((Get-Item "$BERT_B_MODEL_PATH/model.safetensors").length / 1MB, 2)
    Write-Host "  BERT B模型大小: ${BERT_B_SIZE}MB" -ForegroundColor Cyan
}

# 检查训练结果文件
Write-Host "5. 检查训练结果..." -ForegroundColor Yellow
$training_results_path = "$BERT_A_MODEL_PATH/../training_results.json"
if (Test-Path $training_results_path) {
    Write-Host "✓ BERT A训练结果文件存在" -ForegroundColor Green
    try {
        $training_data = Get-Content $training_results_path | ConvertFrom-Json
        if ($training_data.accuracy) {
            Write-Host "  准确率: $($training_data.accuracy)" -ForegroundColor Cyan
        }
        if ($training_data.f1_macro) {
            Write-Host "  F1分数: $($training_data.f1_macro)" -ForegroundColor Cyan
        }
    } catch {
        Write-Host "  无法读取训练结果详情" -ForegroundColor Yellow
    }
} else {
    Write-Host "⚠ BERT A训练结果文件不存在" -ForegroundColor Yellow
}

# 重新构建镜像
Write-Host "6. 重新构建Docker镜像..." -ForegroundColor Yellow
docker-compose build --no-cache crypto_expert

if ($LASTEXITCODE -ne 0) {
    Write-Host "错误：Docker镜像构建失败" -ForegroundColor Red
    exit 1
}

Write-Host "✓ Docker镜像构建成功" -ForegroundColor Green

# 启动服务
Write-Host "7. 启动Docker服务..." -ForegroundColor Yellow
docker-compose up -d

if ($LASTEXITCODE -ne 0) {
    Write-Host "错误：Docker服务启动失败" -ForegroundColor Red
    exit 1
}

Write-Host "✓ Docker服务启动成功" -ForegroundColor Green

# 等待服务初始化
Write-Host "8. 等待服务初始化..." -ForegroundColor Yellow
Start-Sleep 10

# 检查服务状态
Write-Host "9. 检查服务状态..." -ForegroundColor Yellow
docker-compose ps

# 检查健康状态
Write-Host "10. 检查API健康状态..." -ForegroundColor Yellow
$MAX_RETRIES = 12
$RETRY_COUNT = 0

while ($RETRY_COUNT -lt $MAX_RETRIES) {
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:8001/api/v1/health" -UseBasicParsing -TimeoutSec 5
        if ($response.StatusCode -eq 200) {
            Write-Host "✓ API服务健康检查通过" -ForegroundColor Green
            break
        }
    } catch {
        # 忽略错误，继续重试
    }
    
    Write-Host "等待API服务启动... $(($RETRY_COUNT + 1))/$MAX_RETRIES" -ForegroundColor Yellow
    Start-Sleep 5
    $RETRY_COUNT++
}

if ($RETRY_COUNT -eq $MAX_RETRIES) {
    Write-Host "⚠ API服务健康检查超时，请检查日志" -ForegroundColor Yellow
    Write-Host "查看日志命令: docker-compose logs crypto_expert" -ForegroundColor Cyan
} else {
    # 测试BERT模型加载
    Write-Host "11. 测试BERT模型加载..." -ForegroundColor Yellow
    try {
        $body = @{
            message = "测试分类"
            user_id = "test"
            conversation_id = "test"
        } | ConvertTo-Json
        
        $response = Invoke-RestMethod -Uri "http://localhost:8001/api/v1/chat" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 10
        
        if ($response.classification) {
            Write-Host "✓ BERT分类功能正常" -ForegroundColor Green
            Write-Host "  分类结果: $($response.classification.question_type)" -ForegroundColor Cyan
            Write-Host "  置信度: $($response.classification.confidence)" -ForegroundColor Cyan
        } else {
            Write-Host "⚠ 分类信息缺失" -ForegroundColor Yellow
        }
    } catch {
        Write-Host "⚠ 分类测试失败: $($_.Exception.Message)" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "=== Docker重构完成 ===" -ForegroundColor Green
Write-Host "服务地址:" -ForegroundColor Cyan
Write-Host "  - API服务: http://localhost:8001" -ForegroundColor White
Write-Host "  - ChromaDB: http://localhost:8000" -ForegroundColor White
Write-Host "  - DynamoDB: http://localhost:8002" -ForegroundColor White
Write-Host "  - 网页聊天: file://$(Get-Location)/crypto_chat/index.html" -ForegroundColor White
Write-Host ""
Write-Host "常用命令:" -ForegroundColor Cyan
Write-Host "  - 查看日志: docker-compose logs crypto_expert" -ForegroundColor White
Write-Host "  - 停止服务: docker-compose down" -ForegroundColor White
Write-Host "  - 重启服务: docker-compose restart crypto_expert" -ForegroundColor White
Write-Host "  - 进入容器: docker-compose exec crypto_expert bash" -ForegroundColor White
