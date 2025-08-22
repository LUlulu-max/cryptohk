"""
通用智能对话重构系统
Universal Intelligent Conversation Reformulation System

提供跨领域的对话历史记忆和语义重构功能
"""
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
import re
import json
from src.utils.logging import get_logger

logger = get_logger(__name__)

@dataclass
class ConversationEntity:
    """对话实体"""
    name: str          # 实体名称
    type: str          # 实体类型 (person, object, concept, etc.)
    mentions: List[str] # 所有提及方式
    first_mentioned: datetime
    last_mentioned: datetime
    importance_score: float  # 重要性评分
    context: str       # 上下文信息

@dataclass
class ReformulationContext:
    """重构上下文"""
    original_query: str
    entities: List[ConversationEntity]
    conversation_history: List[Dict[str, Any]]
    language: str
    confidence: float

class UniversalReformulationEngine:
    """通用重构引擎"""
    
    def __init__(self):
        self.entity_extractors = self._init_entity_extractors()
        self.reference_patterns = self._init_reference_patterns()
        self.reformulation_strategies = self._init_reformulation_strategies()
        
    def _init_entity_extractors(self) -> Dict[str, Any]:
        """初始化实体提取器"""
        return {
            'zh': {
                # 中文实体模式
                'nouns': r'[\u4e00-\u9fff]{2,}(?:是什么|有什么|如何|怎么|哪里|什么时候)',
                'proper_nouns': r'[A-Z][a-zA-Z]+|[\u4e00-\u9fff]{2,}(?=的|是|在|有)',
                'technical_terms': r'(?:比特币|以太坊|区块链|加密货币|冷钱包|热钱包|DeFi|NFT)',
                'products': r'(?:钱包|软件|应用|平台|设备|工具)',
            },
            'en': {
                'nouns': r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
                'proper_nouns': r'\b[A-Z][a-zA-Z]+\b',
                'technical_terms': r'\b(?:Bitcoin|Ethereum|blockchain|cryptocurrency|wallet|DeFi|NFT)\b',
                'products': r'\b(?:wallet|software|application|platform|device|tool)\b',
            }
        }
    
    def _init_reference_patterns(self) -> Dict[str, List[str]]:
        """初始化指代词模式"""
        return {
            'zh': {
                'pronouns': ['它', '这个', '那个', '这些', '那些', '其', '此'],
                'quantifiers': ['一个', '一些', '几个', '那种', '这种', '同样的'],
                'actions': ['买', '购买', '获得', '使用', '安装', '下载'],
                'questions': ['是什么', '怎么样', '如何', '在哪里', '什么时候', '为什么'],
                'possessives': ['的', '之', '其的'],
            },
            'en': {
                'pronouns': ['it', 'this', 'that', 'these', 'those', 'they', 'them'],
                'quantifiers': ['one', 'some', 'any', 'such', 'same'],
                'actions': ['buy', 'purchase', 'get', 'use', 'install', 'download'],
                'questions': ['what', 'how', 'where', 'when', 'why', 'which'],
                'possessives': ['its', 'their', 'the'],
            }
        }
    
    def _init_reformulation_strategies(self) -> Dict[str, Any]:
        """初始化重构策略"""
        return {
            'simple_replacement': self._simple_pronoun_replacement,
            'contextual_expansion': self._contextual_expansion,
            'semantic_completion': self._semantic_completion,
            'intent_preservation': self._intent_preservation,
        }
    
    def extract_entities(self, text: str, language: str) -> List[ConversationEntity]:
        """从文本中提取实体"""
        entities = []
        now = datetime.now()
        
        extractors = self.entity_extractors.get(language, self.entity_extractors['en'])
        
        for entity_type, pattern in extractors.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if isinstance(match, tuple):
                    match = match[0]
                
                # 清理和标准化实体名称
                clean_name = self._clean_entity_name(match, language)
                if clean_name and len(clean_name) > 1:
                    entity = ConversationEntity(
                        name=clean_name,
                        type=entity_type,
                        mentions=[match],
                        first_mentioned=now,
                        last_mentioned=now,
                        importance_score=self._calculate_importance(clean_name, entity_type),
                        context=text[:100]  # 前100字符作为上下文
                    )
                    entities.append(entity)
        
        return entities
    
    def _clean_entity_name(self, name: str, language: str) -> str:
        """清理实体名称"""
        # 移除常见的修饰词
        if language == 'zh':
            # 移除中文修饰词
            name = re.sub(r'(是什么|有什么|如何|怎么|哪里|什么时候|的)$', '', name)
        else:
            # 移除英文修饰词
            name = re.sub(r'\b(what|how|where|when|why|the|a|an)\b', '', name, flags=re.IGNORECASE)
        
        return name.strip()
    
    def _calculate_importance(self, name: str, entity_type: str) -> float:
        """计算实体重要性"""
        base_score = 0.5
        
        # 技术术语更重要
        if entity_type == 'technical_terms':
            base_score += 0.3
        
        # 专有名词较重要
        if entity_type == 'proper_nouns':
            base_score += 0.2
        
        # 长度因子
        length_factor = min(len(name) / 10, 0.2)
        
        return min(base_score + length_factor, 1.0)
    
    def detect_reference_need(self, query: str, language: str) -> Tuple[bool, List[str]]:
        """检测是否需要重构"""
        patterns = self.reference_patterns.get(language, self.reference_patterns['en'])
        found_references = []
        
        query_lower = query.lower()
        
        for pattern_type, words in patterns.items():
            for word in words:
                # 中文直接匹配，英文使用单词边界
                if language == 'zh':
                    if word in query_lower:
                        found_references.append(f"{pattern_type}:{word}")
                else:
                    if re.search(r'\b' + re.escape(word) + r'\b', query_lower):
                        found_references.append(f"{pattern_type}:{word}")
        
        return len(found_references) > 0, found_references
    
    def build_reformulation_context(self, 
                                   query: str, 
                                   conversation_history: List[Dict[str, Any]], 
                                   language: str) -> ReformulationContext:
        """构建重构上下文"""
        # 从对话历史中提取所有实体
        all_entities = []
        
        for message in conversation_history[-10:]:  # 只考虑最近10条消息
            content = message.get('content', '')
            if content:
                entities = self.extract_entities(content, language)
                all_entities.extend(entities)
        
        # 合并重复实体并更新重要性
        merged_entities = self._merge_entities(all_entities)
        
        # 按重要性和时间排序
        sorted_entities = sorted(merged_entities, 
                                key=lambda x: (x.importance_score, x.last_mentioned), 
                                reverse=True)
        
        return ReformulationContext(
            original_query=query,
            entities=sorted_entities[:5],  # 只保留前5个最重要的实体
            conversation_history=conversation_history,
            language=language,
            confidence=self._calculate_confidence(query, sorted_entities)
        )
    
    def _merge_entities(self, entities: List[ConversationEntity]) -> List[ConversationEntity]:
        """合并重复实体"""
        entity_dict = {}
        
        for entity in entities:
            key = entity.name.lower()
            if key in entity_dict:
                # 合并实体
                existing = entity_dict[key]
                existing.mentions.extend(entity.mentions)
                existing.last_mentioned = max(existing.last_mentioned, entity.last_mentioned)
                existing.importance_score = max(existing.importance_score, entity.importance_score)
            else:
                entity_dict[key] = entity
        
        return list(entity_dict.values())
    
    def _calculate_confidence(self, query: str, entities: List[ConversationEntity]) -> float:
        """计算重构置信度"""
        base_confidence = 0.3
        
        # 如果有高重要性实体
        if entities and entities[0].importance_score > 0.7:
            base_confidence += 0.3
        
        # 如果查询很短（更可能需要重构）
        if len(query.split()) <= 5:
            base_confidence += 0.2
        
        # 如果包含多个指代词
        needs_ref, references = self.detect_reference_need(query, 'zh' if any('\u4e00' <= c <= '\u9fff' for c in query) else 'en')
        if len(references) > 1:
            base_confidence += 0.2
        
        return min(base_confidence, 1.0)
    
    def reformulate_query(self, context: ReformulationContext) -> Optional[str]:
        """执行查询重构"""
        if not context.entities:
            return None
        
        # 选择最佳重构策略
        strategy = self._select_strategy(context)
        
        # 执行重构
        reformulated = strategy(context)
        
        # 验证重构质量
        if self._validate_reformulation(context.original_query, reformulated, context):
            return reformulated
        
        return None
    
    def _select_strategy(self, context: ReformulationContext) -> callable:
        """选择重构策略"""
        # 简单情况：直接替换代词
        if context.confidence > 0.8:
            return self._simple_pronoun_replacement
        
        # 中等复杂度：上下文扩展
        if context.confidence > 0.5:
            return self._contextual_expansion
        
        # 复杂情况：语义完善
        return self._semantic_completion
    
    def _simple_pronoun_replacement(self, context: ReformulationContext) -> str:
        """简单代词替换策略"""
        query = context.original_query
        top_entity = context.entities[0] if context.entities else None
        
        if not top_entity:
            return query
        
        # 定义替换模式
        if context.language == 'zh':
            replacements = {
                '它': top_entity.name,
                '这个': top_entity.name,
                '那个': top_entity.name,
                '一个': f"一个{top_entity.name}",
            }
        else:
            replacements = {
                'it': top_entity.name,
                'this': top_entity.name,
                'that': top_entity.name,
                'one': f"one {top_entity.name}",
            }
        
        reformulated = query
        for old, new in replacements.items():
            if context.language == 'zh':
                reformulated = reformulated.replace(old, new)
            else:
                reformulated = re.sub(r'\b' + re.escape(old) + r'\b', new, reformulated, flags=re.IGNORECASE)
        
        return reformulated
    
    def _contextual_expansion(self, context: ReformulationContext) -> str:
        """上下文扩展策略"""
        # 在简单替换基础上，添加更多上下文信息
        base_reformulation = self._simple_pronoun_replacement(context)
        
        # 可以在这里添加更复杂的上下文扩展逻辑
        return base_reformulation
    
    def _semantic_completion(self, context: ReformulationContext) -> str:
        """语义完善策略"""
        # 最复杂的重构策略，考虑语义完整性
        return self._contextual_expansion(context)
    
    def _intent_preservation(self, context: ReformulationContext) -> str:
        """意图保持策略"""
        # 确保重构后的查询保持原始意图
        return self._simple_pronoun_replacement(context)
    
    def _validate_reformulation(self, original: str, reformulated: str, context: ReformulationContext) -> bool:
        """验证重构质量"""
        if not reformulated or reformulated == original:
            return False
        
        # 长度检查
        if len(reformulated) > len(original) * 3:
            return False
        
        # 确保包含实体
        if context.entities:
            top_entity = context.entities[0]
            if top_entity.name not in reformulated:
                return False
        
        return True


class UniversalChatHistoryManager:
    """通用对话历史管理器"""
    
    def __init__(self):
        self.reformulation_engine = UniversalReformulationEngine()
        self.conversations = {}  # 存储对话历史
    
    def add_message(self, conversation_id: str, role: str, content: str, metadata: Optional[Dict] = None):
        """添加消息到对话历史"""
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []
        
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now(),
            'metadata': metadata or {}
        }
        
        self.conversations[conversation_id].append(message)
        
        # 保持历史长度合理
        if len(self.conversations[conversation_id]) > 50:
            self.conversations[conversation_id] = self.conversations[conversation_id][-30:]
    
    def should_reformulate(self, query: str, conversation_id: str) -> bool:
        """判断是否需要重构"""
        if conversation_id not in self.conversations:
            return False
        
        # 检测语言
        language = 'zh' if any('\u4e00' <= c <= '\u9fff' for c in query) else 'en'
        
        # 检测指代词
        needs_ref, _ = self.reformulation_engine.detect_reference_need(query, language)
        
        # 检查是否有足够的历史上下文
        has_context = len(self.conversations[conversation_id]) > 0
        
        return needs_ref and has_context
    
    def reformulate_query(self, query: str, conversation_id: str) -> Optional[str]:
        """重构查询"""
        if not self.should_reformulate(query, conversation_id):
            return None
        
        # 检测语言
        language = 'zh' if any('\u4e00' <= c <= '\u9fff' for c in query) else 'en'
        
        # 构建重构上下文
        context = self.reformulation_engine.build_reformulation_context(
            query=query,
            conversation_history=self.conversations[conversation_id],
            language=language
        )
        
        # 执行重构
        reformulated = self.reformulation_engine.reformulate_query(context)
        
        if reformulated:
            logger.info(f"Query reformulated: '{query}' -> '{reformulated}'")
        
        return reformulated
    
    def get_conversation_summary(self, conversation_id: str, limit: int = 10) -> str:
        """获取对话摘要"""
        if conversation_id not in self.conversations:
            return "无对话历史"
        
        messages = self.conversations[conversation_id][-limit:]
        summary_parts = []
        
        for msg in messages:
            role = "用户" if msg['role'] == 'user' else "助手"
            content = msg['content'][:100]  # 截取前100字符
            summary_parts.append(f"{role}: {content}")
        
        return "\n".join(summary_parts)


# 全局实例
universal_chat_manager = UniversalChatHistoryManager()
