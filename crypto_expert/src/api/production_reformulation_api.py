"""
生产级通用重构系统集成
Production Universal Reformulation System Integration

为生产环境提供统一的重构接口
"""
import os
import sys
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import logging

# 添加路径支持
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.enhanced_reformulation_service import enhanced_reformulation_service

logger = logging.getLogger(__name__)

@dataclass
class ReformulationResponse:
    """重构响应结构"""
    original_query: str
    reformulated_query: Optional[str]
    needs_reformulation: bool
    confidence_score: float
    entities_detected: List[str]
    language: str
    conversation_id: str
    processing_time_ms: float

class ProductionReformulationAPI:
    """生产级重构API"""
    
    def __init__(self):
        self.service = enhanced_reformulation_service
        self.stats = {
            'total_requests': 0,
            'reformulation_success': 0,
            'reformulation_attempts': 0,
            'languages_supported': ['zh', 'en'],
            'average_processing_time': 0.0
        }
    
    def process_query(
        self, 
        query: str, 
        conversation_id: str,
        context_messages: Optional[List[Dict[str, str]]] = None,
        force_reformulation: bool = False
    ) -> ReformulationResponse:
        """
        处理单个查询的重构请求
        
        Args:
            query: 用户查询
            conversation_id: 对话ID
            context_messages: 可选的上下文消息
            force_reformulation: 强制重构
        
        Returns:
            ReformulationResponse: 重构结果
        """
        import time
        start_time = time.time()
        
        try:
            self.stats['total_requests'] += 1
            
            # 如果提供了上下文消息，先添加到历史
            if context_messages:
                for msg in context_messages:
                    if msg.get('role') == 'user':
                        self.service.add_user_message(conversation_id, msg['content'])
                    elif msg.get('role') == 'assistant':
                        self.service.add_assistant_message(conversation_id, msg['content'])
            
            # 分析查询复杂度
            analysis = self.service.analyze_query_complexity(query, conversation_id)
            
            # 判断是否需要重构
            needs_ref = force_reformulation or self.service.needs_reformulation(query, conversation_id)
            
            reformulated_query = None
            confidence_score = 0.0
            
            if needs_ref:
                self.stats['reformulation_attempts'] += 1
                reformulated_query = self.service.reformulate_query(query, conversation_id)
                
                if reformulated_query:
                    self.stats['reformulation_success'] += 1
                    confidence_score = analysis.get('complexity_score', 0.0)
            
            # 添加当前查询到历史
            self.service.add_user_message(conversation_id, query)
            
            processing_time = (time.time() - start_time) * 1000
            
            # 更新平均处理时间
            self._update_processing_time(processing_time)
            
            return ReformulationResponse(
                original_query=query,
                reformulated_query=reformulated_query,
                needs_reformulation=needs_ref,
                confidence_score=confidence_score,
                entities_detected=analysis.get('entities', []),
                language=analysis.get('language', 'unknown'),
                conversation_id=conversation_id,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            processing_time = (time.time() - start_time) * 1000
            
            return ReformulationResponse(
                original_query=query,
                reformulated_query=None,
                needs_reformulation=False,
                confidence_score=0.0,
                entities_detected=[],
                language='unknown',
                conversation_id=conversation_id,
                processing_time_ms=processing_time
            )
    
    def batch_process(
        self, 
        queries: List[Dict[str, Any]]
    ) -> List[ReformulationResponse]:
        """
        批量处理多个查询
        
        Args:
            queries: 查询列表，每个包含 {'query': str, 'conversation_id': str, 'context': []}
        
        Returns:
            List[ReformulationResponse]: 处理结果列表
        """
        results = []
        
        for query_data in queries:
            query = query_data.get('query', '')
            conv_id = query_data.get('conversation_id', 'default')
            context = query_data.get('context', [])
            force = query_data.get('force_reformulation', False)
            
            result = self.process_query(
                query=query,
                conversation_id=conv_id,
                context_messages=context,
                force_reformulation=force
            )
            results.append(result)
        
        return results
    
    def add_conversation_context(
        self, 
        conversation_id: str, 
        messages: List[Dict[str, str]]
    ) -> bool:
        """
        为对话添加上下文
        
        Args:
            conversation_id: 对话ID
            messages: 消息列表
        
        Returns:
            bool: 是否成功
        """
        try:
            for msg in messages:
                role = msg.get('role', '')
                content = msg.get('content', '')
                
                if role == 'user':
                    self.service.add_user_message(conversation_id, content)
                elif role == 'assistant':
                    self.service.add_assistant_message(conversation_id, content)
            
            return True
            
        except Exception as e:
            logger.error(f"Error adding conversation context: {e}")
            return False
    
    def get_conversation_summary(self, conversation_id: str) -> Dict[str, Any]:
        """
        获取对话摘要
        
        Args:
            conversation_id: 对话ID
        
        Returns:
            Dict: 对话摘要信息
        """
        try:
            # 获取对话历史
            history = self.service.universal_engine.conversation_manager.get_conversation(conversation_id)
            
            if not history:
                return {
                    'conversation_id': conversation_id,
                    'message_count': 0,
                    'entities': [],
                    'languages': [],
                    'status': 'not_found'
                }
            
            # 分析对话统计
            user_messages = [msg for msg in history.messages if msg.role == 'user']
            assistant_messages = [msg for msg in history.messages if msg.role == 'assistant']
            
            # 提取所有实体
            all_entities = set()
            languages = set()
            
            for msg in user_messages:
                # 简单实体提取
                entities = self.service.universal_engine._extract_entities(msg.content)
                all_entities.update([e.name for e in entities])
                
                # 语言检测
                lang = self.service.universal_engine._detect_language(msg.content)
                languages.add(lang)
            
            return {
                'conversation_id': conversation_id,
                'message_count': len(history.messages),
                'user_messages': len(user_messages),
                'assistant_messages': len(assistant_messages),
                'entities': list(all_entities),
                'languages': list(languages),
                'last_updated': history.last_updated.isoformat() if history.last_updated else None,
                'status': 'active'
            }
            
        except Exception as e:
            logger.error(f"Error getting conversation summary: {e}")
            return {
                'conversation_id': conversation_id,
                'status': 'error',
                'error': str(e)
            }
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        success_rate = 0.0
        if self.stats['reformulation_attempts'] > 0:
            success_rate = (self.stats['reformulation_success'] / self.stats['reformulation_attempts']) * 100
        
        return {
            'total_requests': self.stats['total_requests'],
            'reformulation_attempts': self.stats['reformulation_attempts'],
            'reformulation_success': self.stats['reformulation_success'],
            'success_rate_percent': round(success_rate, 2),
            'average_processing_time_ms': round(self.stats['average_processing_time'], 2),
            'languages_supported': self.stats['languages_supported'],
            'active_conversations': len(self.service.universal_engine.conversation_manager.conversations)
        }
    
    def _update_processing_time(self, new_time: float):
        """更新平均处理时间"""
        if self.stats['average_processing_time'] == 0.0:
            self.stats['average_processing_time'] = new_time
        else:
            # 移动平均
            self.stats['average_processing_time'] = (
                self.stats['average_processing_time'] * 0.9 + new_time * 0.1
            )
    
    def health_check(self) -> Dict[str, Any]:
        """系统健康检查"""
        try:
            # 测试基本功能
            test_query = "这是一个测试查询"
            test_conv_id = "health_check_test"
            
            result = self.process_query(test_query, test_conv_id)
            
            return {
                'status': 'healthy',
                'universal_engine': 'operational',
                'conversation_manager': 'operational',
                'test_processing_time_ms': result.processing_time_ms,
                'timestamp': time.time()
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'timestamp': time.time()
            }

# 全局实例
production_reformulation_api = ProductionReformulationAPI()

# 便捷函数
def reformulate_query_simple(query: str, conversation_id: str = "default") -> Optional[str]:
    """简化的重构函数"""
    response = production_reformulation_api.process_query(query, conversation_id)
    return response.reformulated_query

def analyze_query_simple(query: str, conversation_id: str = "default") -> Dict[str, Any]:
    """简化的分析函数"""
    response = production_reformulation_api.process_query(query, conversation_id)
    return {
        'needs_reformulation': response.needs_reformulation,
        'confidence': response.confidence_score,
        'entities': response.entities_detected,
        'language': response.language,
        'processing_time': response.processing_time_ms
    }
