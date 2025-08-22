import uuid
from src.services.query_reformulation_service import query_reformulation_service
from src.services.chat_history_integration import chat_history_integration

cid = str(uuid.uuid4())
chat_history_integration.save_user_message(cid, '比特币是什么？')
chat_history_integration.save_assistant_message(cid, '比特币是一种去中心化的数字加密货币。')
print('重构1:', query_reformulation_service.reformulate_query('它安全吗？', cid, {'variant': 'zh-hans'}))

cid2 = str(uuid.uuid4())
chat_history_integration.save_user_message(cid2, '冷钱包是什么？')
chat_history_integration.save_assistant_message(cid2, '冷钱包是一种离线存储加密货币的方式。')
print('重构2:', query_reformulation_service.reformulate_query('可以买一个吗？', cid2, {'variant': 'zh-hans'}))