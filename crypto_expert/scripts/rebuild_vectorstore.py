import os
import sys
import logging
from datetime import datetime
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.ingestion.embeddings import VectorStore
from src.models.schemas import Document
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_documents(data_dir: str) -> list:
    """从数据目录加载文档"""
    documents = []
    try:
        # 遍历数据目录中的所有文件
        for root, _, files in os.walk(data_dir):
            for file in files:
                if file.endswith(('.txt', '.md', '.json', '.jsonl')):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        
                        # 创建文档对象
                        doc = Document(
                            content=content,
                            source=file_path,
                            metadata={
                                "filename": file,
                                "file_type": file.split('.')[-1],
                                "path": file_path
                            },
                            timestamp=datetime.now()
                        )
                        documents.append(doc)
                        logger.info(f"Loaded document: {file_path}")
    
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        raise
    
    return documents

def rebuild_vectorstore():
    """重建向量库"""
    try:
        # 初始化向量存储
        vector_store = VectorStore()
        
        # 删除现有集合
        logger.info("Deleting existing collection...")
        vector_store.delete_collection()
        
        # 重新初始化客户端（这会创建新的集合）
        logger.info("Reinitializing vector store...")
        vector_store._initialize_client()
        
        # 加载文档
        data_dir = os.path.join(project_root, "data")  # 使用项目根目录下的data目录
        logger.info(f"Loading documents from {data_dir}...")
        documents = load_documents(data_dir)
        
        # 添加文档到向量存储
        logger.info(f"Adding {len(documents)} documents to vector store...")
        total_chunks = vector_store.add_documents(documents)
        
        logger.info(f"Successfully rebuilt vector store with {total_chunks} chunks")
        
        # 获取并显示集合统计信息
        stats = vector_store.get_collection_stats()
        logger.info(f"Collection stats: {stats}")
        
    except Exception as e:
        logger.error(f"Error rebuilding vector store: {e}")
        raise

if __name__ == "__main__":
    logger.info("Starting vector store rebuild process...")
    rebuild_vectorstore()
    logger.info("Vector store rebuild process completed")