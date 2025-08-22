# 通用智能重构系统 - 集成指南
# Universal Intelligent Reformulation System - Integration Guide

## 🎯 系统概述

通用智能重构系统是一个跨领域的对话查询重构引擎，能够智能识别用户查询中的指代词、不完整表达，并结合对话历史提供精准的查询重构。

### 核心功能
- **智能实体识别**: 自动提取和追踪对话中的关键实体
- **上下文感知重构**: 基于对话历史进行精准的查询补全
- **多语言支持**: 支持中文和英文查询处理
- **对话记忆管理**: 维护长期对话上下文和实体重要性
- **多重重构策略**: 简单替换、上下文扩展、语义补全

## 🏗️ 系统架构

### 核心组件

1. **UniversalReformulationEngine** (`src/services/universal_reformulation.py`)
   - 通用重构引擎核心
   - 实体提取和管理
   - 多策略重构逻辑

2. **EnhancedQueryReformulationService** (`src/services/enhanced_reformulation_service.py`)
   - 增强重构服务包装器
   - 提供高级API接口
   - 集成对话管理

3. **ProductionReformulationAPI** (`src/api/production_reformulation_api.py`)
   - 生产级API接口
   - 批量处理支持
   - 性能监控和统计

4. **Flask API Endpoints** (`src/api/reformulation_endpoints.py`)
   - RESTful API端点
   - HTTP接口封装
   - 错误处理和响应格式化

### 数据流

```
用户查询 → 语言检测 → 实体提取 → 重构决策 → 策略选择 → 查询重构 → 结果验证
    ↓
对话历史更新 ← 实体重要性更新 ← 上下文管理 ← 结果输出
```

## 🚀 快速开始

### 1. 基础使用

```python
from services.enhanced_reformulation_service import enhanced_reformulation_service

# 建立对话上下文
conv_id = "user_123"
enhanced_reformulation_service.add_user_message(conv_id, "什么是比特币？")
enhanced_reformulation_service.add_assistant_message(conv_id, "比特币是一种数字货币...")

# 重构查询
user_query = "它的价格是多少？"
reformulated = enhanced_reformulation_service.reformulate_query(user_query, conv_id)
print(reformulated)  # "比特币的价格是多少？"
```

### 2. API接口使用

启动API服务:
```bash
python src/api/reformulation_endpoints.py
```

调用API:
```bash
curl -X POST http://localhost:5000/api/reformulation/simple \
  -H "Content-Type: application/json" \
  -d '{"query": "它的价格是多少？", "conversation_id": "test_123"}'
```

### 3. 生产环境集成

```python
from api.production_reformulation_api import production_reformulation_api

# 处理单个查询
response = production_reformulation_api.process_query(
    query="这个功能怎么使用？",
    conversation_id="prod_session_456",
    context_messages=[
        {"role": "user", "content": "什么是智能合约？"},
        {"role": "assistant", "content": "智能合约是自动执行的程序..."}
    ]
)

print(f"原查询: {response.original_query}")
print(f"重构后: {response.reformulated_query}")
print(f"置信度: {response.confidence_score}")
```

## 📚 API 参考

### RESTful API 端点

#### 1. 简单重构接口
```
POST /api/reformulation/simple
```

请求体:
```json
{
  "query": "用户查询",
  "conversation_id": "对话ID"
}
```

响应:
```json
{
  "success": true,
  "data": {
    "original": "它的价格是多少？",
    "reformulated": "比特币的价格是多少？",
    "needs_reformulation": true,
    "confidence": 0.85,
    "entities": ["比特币"],
    "language": "zh",
    "processing_time_ms": 45.2
  }
}
```

#### 2. 完整处理接口
```
POST /api/reformulation/process
```

请求体:
```json
{
  "query": "用户查询",
  "conversation_id": "对话ID",
  "context": [
    {"role": "user", "content": "历史消息"},
    {"role": "assistant", "content": "助手回复"}
  ],
  "force_reformulation": false
}
```

#### 3. 批量处理接口
```
POST /api/reformulation/batch
```

#### 4. 对话管理接口
```
POST /api/reformulation/conversation/{id}/context
GET  /api/reformulation/conversation/{id}/summary
```

#### 5. 系统监控接口
```
GET /api/reformulation/statistics
GET /api/reformulation/health
```

### Python API 参考

#### UniversalReformulationEngine

```python
class UniversalReformulationEngine:
    def reformulate_query(self, query: str, conversation_id: str) -> Optional[str]
    def add_conversation_context(self, conversation_id: str, messages: List[Message])
    def analyze_query_complexity(self, query: str, conversation_id: str) -> Dict
```

#### EnhancedQueryReformulationService

```python
class EnhancedQueryReformulationService:
    def reformulate_query(self, query: str, conversation_id: str) -> Optional[str]
    def needs_reformulation(self, query: str, conversation_id: str) -> bool
    def analyze_query_complexity(self, query: str, conversation_id: str) -> Dict
    def add_user_message(self, conversation_id: str, content: str)
    def add_assistant_message(self, conversation_id: str, content: str)
```

## 🔧 配置选项

### 重构策略配置

```python
# 在 universal_reformulation.py 中
REFORMULATION_STRATEGIES = [
    'simple_replacement',    # 简单实体替换
    'contextual_expansion',  # 上下文扩展
    'semantic_completion'    # 语义补全
]

# 实体重要性权重
ENTITY_IMPORTANCE_WEIGHTS = {
    'recency': 0.4,      # 最近提及权重
    'frequency': 0.3,    # 提及频率权重
    'role': 0.3         # 角色重要性权重
}
```

### 语言检测配置

```python
# 支持的语言
SUPPORTED_LANGUAGES = ['zh', 'en']

# 语言检测阈值
LANGUAGE_DETECTION_THRESHOLD = 0.7
```

## 🧪 测试

### 运行单元测试
```bash
python test_universal_reformulation.py
```

### 运行API测试
```bash
# 先启动API服务
python src/api/reformulation_endpoints.py

# 然后在另一个终端运行测试
python test_api_endpoints.py
```

### 性能基准测试
```bash
python test_performance_benchmark.py
```

## 📊 监控和调试

### 系统统计信息

```python
stats = production_reformulation_api.get_statistics()
print(f"总请求数: {stats['total_requests']}")
print(f"重构成功率: {stats['success_rate_percent']}%")
print(f"平均处理时间: {stats['average_processing_time_ms']}ms")
```

### 健康检查

```python
health = production_reformulation_api.health_check()
if health['status'] == 'healthy':
    print("✅ 系统运行正常")
else:
    print("❌ 系统异常:", health['error'])
```

### 对话分析

```python
summary = production_reformulation_api.get_conversation_summary("conversation_id")
print(f"消息数: {summary['message_count']}")
print(f"实体: {summary['entities']}")
print(f"语言: {summary['languages']}")
```

## 🔍 故障排除

### 常见问题

1. **重构结果不准确**
   - 检查对话上下文是否充分
   - 验证实体提取是否正确
   - 调整重构策略权重

2. **性能问题**
   - 启用批量处理
   - 检查对话历史大小
   - 优化实体存储

3. **语言检测错误**
   - 增加语言检测样本
   - 调整检测阈值
   - 检查输入编码

### 调试技巧

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

# 分析查询复杂度
analysis = enhanced_reformulation_service.analyze_query_complexity(query, conv_id)
print(f"复杂度分析: {analysis}")

# 检查实体提取
entities = universal_engine._extract_entities(query)
print(f"提取的实体: {[e.name for e in entities]}")
```

## 🚀 部署指南

### Docker 部署

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ ./src/
EXPOSE 5000

CMD ["python", "src/api/reformulation_endpoints.py"]
```

### 生产环境配置

```python
# config/production.py
REFORMULATION_CONFIG = {
    'max_conversation_history': 50,
    'entity_cache_size': 1000,
    'request_timeout': 30,
    'batch_size_limit': 100
}
```

## 📝 最佳实践

1. **对话管理**
   - 定期清理过期对话
   - 限制对话历史长度
   - 实现对话持久化

2. **性能优化**
   - 使用批量处理
   - 缓存重构结果
   - 异步处理长任务

3. **错误处理**
   - 实现降级策略
   - 记录失败案例
   - 监控系统指标

4. **安全考虑**
   - 输入验证和清理
   - 访问频率限制
   - 对话数据加密

## 🤝 贡献指南

1. Fork 项目
2. 创建功能分支
3. 添加测试用例
4. 提交 Pull Request

## 📄 许可证

MIT License - 详见 LICENSE 文件

---

🌟 **通用智能重构系统** - 让对话更智能，让交互更自然！
