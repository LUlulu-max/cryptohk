"""
改进的查询重构服务
Enhanced Query Reformulation Service

基于通用重构引擎的智能查询重构
"""
from typing import Optional, Dict, Any
from src.services.universal_reformulation import universal_chat_manager
from src.utils.logging import get_logger

logger = get_logger(__name__)

class EnhancedQueryReformulationService:
    """增强的查询重构服务"""
    
    def __init__(self):
        self.chat_manager = universal_chat_manager
        
    def add_user_message(self, conversation_id: str, message: str, user_id: str = "default"):
        """添加用户消息"""
        self.chat_manager.add_message(
            conversation_id=conversation_id,
            role='user',
            content=message,
            metadata={'user_id': user_id}
        )
    
    def add_assistant_message(self, conversation_id: str, message: str):
        """添加助手消息"""
        self.chat_manager.add_message(
            conversation_id=conversation_id,
            role='assistant',
            content=message
        )
    
    def needs_reformulation(self, query: str, conversation_id: str) -> bool:
        """判断是否需要重构"""
        return self.chat_manager.should_reformulate(query, conversation_id)
    
    def reformulate_query(self, query: str, conversation_id: str, language_info: Optional[Dict] = None) -> Optional[str]:
        """重构查询"""
        try:
            # 使用新的通用重构系统
            reformulated = self.chat_manager.reformulate_query(query, conversation_id)
            
            if reformulated:
                logger.info(f"Enhanced reformulation: '{query}' -> '{reformulated}'")
                return reformulated
            else:
                logger.info(f"No reformulation needed for: '{query}'")
                return None
                
        except Exception as e:
            logger.error(f"Error in enhanced reformulation: {e}")
            return None
    
    def get_conversation_context(self, conversation_id: str, limit: int = 10) -> str:
        """获取对话上下文"""
        return self.chat_manager.get_conversation_summary(conversation_id, limit)
    
    def analyze_query_complexity(self, query: str, conversation_id: str) -> Dict[str, Any]:
        """分析查询复杂度"""
        # 检测语言
        language = 'zh' if any('\u4e00' <= c <= '\u9fff' for c in query) else 'en'
        
        # 检测指代词
        engine = self.chat_manager.reformulation_engine
        needs_ref, references = engine.detect_reference_need(query, language)
        
        # 获取实体
        entities = []
        if conversation_id in self.chat_manager.conversations:
            context = engine.build_reformulation_context(
                query, 
                self.chat_manager.conversations[conversation_id], 
                language
            )
            entities = [e.name for e in context.entities]
        
        return {
            'language': language,
            'needs_reformulation': needs_ref,
            'reference_patterns': references,
            'available_entities': entities,
            'query_length': len(query.split()),
            'complexity_score': self._calculate_complexity(query, needs_ref, len(entities))
        }
    
    def _calculate_complexity(self, query: str, needs_ref: bool, entity_count: int) -> float:
        """计算查询复杂度"""
        score = 0.0
        
        # 基础复杂度
        word_count = len(query.split())
        if word_count <= 3:
            score += 0.3  # 短查询通常更复杂（需要更多上下文）
        
        # 指代词复杂度
        if needs_ref:
            score += 0.4
        
        # 实体可用性
        if entity_count > 0:
            score -= 0.2  # 有实体可用，降低复杂度
        
        return min(max(score, 0.0), 1.0)


# 全局实例
enhanced_reformulation_service = EnhancedQueryReformulationService()
