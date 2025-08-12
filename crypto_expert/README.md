# 加密货币专家系统 🚀

基于双BERT模型的智能分类系统，提供4分类和30分类的联动推理能力。

## 🏗️ 系统架构

```
用户输入 → BERT_A (4分类) → BERT_B (30分类) → 综合结果
```

- **BERT_A**: 4分类模型，识别消息的主要类型
- **BERT_B**: 30分类模型，提供细分类别识别
- **联动推理**: 两个模型协同工作，提供更准确的分类结果

## 📁 项目结构

```
crypto_expert/
├── bert_finetuned_A/           # BERT_A模型 (4分类)
│   ├── classification_model/
│   │   └── final/             # 训练好的模型
│   └── train_4class.py        # 训练脚本
├── bert_finetuned_B/           # BERT_B模型 (30分类)
│   ├── classification_model/
│   │   └── final/             # 训练好的模型
│   └── train_bert_classification.py  # 训练脚本
├── inference_pipeline.py       # 推理管道
├── app.py                      # FastAPI Web应用
├── Dockerfile                  # Docker镜像配置
├── docker-compose.yml          # Docker Compose配置
├── deploy.sh                   # 部署脚本
├── requirements.txt            # Python依赖
└── README.md                   # 说明文档
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.9+
- Docker & Docker Compose
- 至少8GB内存
- 推荐使用GPU (CUDA 11.0+)

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行推理管道

```bash
# 直接运行Python脚本
python inference_pipeline.py

# 或者启动Web服务
python app.py
```

### 4. 使用Docker部署

```bash
# 给部署脚本执行权限
chmod +x deploy.sh

# 启动服务
./deploy.sh start

# 查看状态
./deploy.sh status

# 查看日志
./deploy.sh logs

# 停止服务
./deploy.sh stop
```

## 🔧 使用方法

### 1. Python API

```python
from inference_pipeline import CryptoExpertPipeline

# 初始化管道
pipeline = CryptoExpertPipeline()

# 单个文本预测
result = pipeline.pipeline_predict("我想了解比特币的价格走势")
print(result)

# 批量预测
texts = ["文本1", "文本2", "文本3"]
results = pipeline.batch_predict(texts)
```

### 2. Web API

启动Web服务后，可以通过以下接口使用：

#### 健康检查
```bash
curl http://localhost:8000/health
```

#### 单个预测
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "我想了解比特币的价格走势"}'
```

#### 批量预测
```bash
curl -X POST http://localhost:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["文本1", "文本2", "文本3"]}'
```

#### 获取模型信息
```bash
curl http://localhost:8000/model_info
```

### 3. 查看API文档

访问 `http://localhost:8000/docs` 查看完整的API文档。

## 📊 分类标签

### 4分类 (BERT_A)
- `0`: general_inquiry - 一般咨询
- `1`: trading_service - 交易服务
- `2`: technical_support - 技术支持
- `3`: account_management - 账户管理

### 30分类 (BERT_B)
- `0-29`: 涵盖钱包安全、汇率、挖矿、区块链技术、DeFi、NFT等详细分类

## 🐳 Docker部署

### 1. 构建镜像

```bash
docker-compose build
```

### 2. 启动服务

```bash
docker-compose up -d
```

### 3. 查看状态

```bash
docker-compose ps
```

### 4. 查看日志

```bash
docker-compose logs -f crypto-expert
```

## 🔍 监控和调试

### 1. 健康检查

```bash
curl http://localhost:8000/health
```

### 2. 查看服务状态

```bash
./deploy.sh status
```

### 3. 查看实时日志

```bash
./deploy.sh logs
```

### 4. 测试API接口

```bash
./deploy.sh test
```

## 📈 性能优化

### 1. GPU加速

如果有GPU，在 `docker-compose.yml` 中设置：
```yaml
environment:
  - CUDA_VISIBLE_DEVICES=0
```

### 2. 模型缓存

系统会自动缓存Hugging Face模型，首次加载较慢，后续会更快。

### 3. 批量处理

使用批量预测接口可以提高处理效率。

## 🛠️ 故障排除

### 1. 模型加载失败

- 检查模型文件路径是否正确
- 确保有足够的内存
- 检查CUDA版本兼容性

### 2. 服务启动失败

- 检查端口是否被占用
- 查看Docker日志
- 确保模型文件存在

### 3. 预测结果异常

- 检查输入文本格式
- 查看模型训练质量
- 检查标签映射是否正确

## 🔄 更新和维护

### 1. 更新模型

```bash
# 重新训练模型后，重启服务
./deploy.sh restart
```

### 2. 更新代码

```bash
# 重新构建镜像
./deploy.sh build
./deploy.sh start
```

### 3. 清理资源

```bash
# 清理所有容器和镜像
./deploy.sh clean
```

## 📝 开发说明

### 1. 添加新的分类标签

在 `inference_pipeline.py` 中修改标签映射：
```python
self.class_4_mapping = {
    0: "new_label_1",
    1: "new_label_2",
    # ...
}
```

### 2. 自定义推理逻辑

继承 `CryptoExpertPipeline` 类并重写相关方法：
```python
class CustomPipeline(CryptoExpertPipeline):
    def custom_predict(self, text):
        # 自定义逻辑
        pass
```

### 3. 扩展API接口

在 `app.py` 中添加新的路由：
```python
@app.post("/custom_endpoint")
async def custom_endpoint(request: CustomRequest):
    # 自定义接口逻辑
    pass
```

## 📞 技术支持

如果遇到问题，请：

1. 查看日志文件
2. 检查系统状态
3. 参考故障排除部分
4. 提交Issue或联系开发团队

## 📄 许可证

本项目采用 MIT 许可证。

## 🤝 贡献

欢迎提交Pull Request和Issue！

---

**注意**: 首次使用需要下载预训练模型，可能需要一些时间。建议在网络良好的环境下使用。
