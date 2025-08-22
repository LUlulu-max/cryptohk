import pytest
from src.services.query_reformulation_service import query_reformulation_service
from src.services.chat_history_integration import chat_history_integration
import uuid



def test_basic_reformulation():
    """测试基本的重构功能"""
    conversation_id = str(uuid.uuid4())
    
    # 测试简体中文
    chat_history_integration.save_user_message(conversation_id, "比特币是什么？")
    chat_history_integration.save_assistant_message(conversation_id, "比特币是一种去中心化的数字加密货币，它使用区块链技术来记录交易。")
    
    # 测试代词"它"
    result = query_reformulation_service.reformulate_query("它安全吗？", conversation_id, {"variant": "zh-hans"})
    assert "比特币" in result and "安全" in result, f"重构结果不符合预期: {result}"
    
    # 测试繁体中文
    conversation_id = str(uuid.uuid4())
    chat_history_integration.save_user_message(conversation_id, "什麼是冷錢包？")
    chat_history_integration.save_assistant_message(conversation_id, "冷錢包是一種離線的加密貨幣儲存設備，提供更高的安全性。")
    
    # 测试"一個"
    result = query_reformulation_service.reformulate_query("可以買一個嗎？", conversation_id, {"variant": "zh-hant"})
    assert "冷錢包" in result and "買" in result, f"重構結果不符合預期: {result}"
    
    # 测试英文
    conversation_id = str(uuid.uuid4())
    chat_history_integration.save_user_message(conversation_id, "What is Ethereum?")
    chat_history_integration.save_assistant_message(conversation_id, "Ethereum is a blockchain platform that enables smart contracts and decentralized applications.")
    
    # 测试代词"it"
    result = query_reformulation_service.reformulate_query("Is it secure?", conversation_id, {"variant": "en"})
    assert "Ethereum" in result and "secure" in result, f"Reformulation result unexpected: {result}"

def test_multiple_entities():
    """测试多个实体的情况"""
    conversation_id = str(uuid.uuid4())
    
    # 简体中文：测试多个实体
    chat_history_integration.save_user_message(conversation_id, "比特币和以太坊有什么区别？")
    chat_history_integration.save_assistant_message(conversation_id, "比特币主要用于价值存储和转移，而以太坊除了可以转账外，还支持智能合约。")
    
    # 测试指代前者
    result = query_reformulation_service.reformulate_query("这个值多少钱？", conversation_id, {"variant": "zh-hans"})
    assert "比特币" in result and "值多少钱" in result, f"重构结果不符合预期: {result}"
    
    # 测试指代后者
    result = query_reformulation_service.reformulate_query("那个怎么买？", conversation_id, {"variant": "zh-hans"})
    assert "以太坊" in result and "怎么买" in result, f"重构结果不符合预期: {result}"

def test_quantity_references():
    """测试数量指代词"""
    conversation_id = str(uuid.uuid4())
    
    # 简体中文：测试"一个"、"两个"
    chat_history_integration.save_user_message(conversation_id, "硬件钱包有什么推荐？")
    chat_history_integration.save_assistant_message(conversation_id, "Ledger和Trezor是两个比较可靠的硬件钱包品牌。")
    
    # 测试"一个"
    result = query_reformulation_service.reformulate_query("买一个大概多少钱？", conversation_id, {"variant": "zh-hans"})
    assert "硬件钱包" in result and "多少钱" in result, f"重构结果不符合预期: {result}"
    
    # 测试"两个"
    result = query_reformulation_service.reformulate_query("这两个有什么区别？", conversation_id, {"variant": "zh-hans"})
    assert ("Ledger" in result or "Trezor" in result) and "区别" in result, f"重构结果不符合预期: {result}"

def test_complex_context():
    """测试复杂上下文"""
    conversation_id = str(uuid.uuid4())
    
    # 多轮对话测试
    chat_history_integration.save_user_message(conversation_id, "什么是DeFi？")
    chat_history_integration.save_assistant_message(conversation_id, "DeFi（去中心化金融）是基于区块链的金融服务系统。")
    chat_history_integration.save_user_message(conversation_id, "它需要使用什么钱包？")
    chat_history_integration.save_assistant_message(conversation_id, "MetaMask是最常用的DeFi钱包之一。")
    
    # 测试多轮后的指代
    result = query_reformulation_service.reformulate_query("这个安全吗？", conversation_id, {"variant": "zh-hans"})
    assert "MetaMask" in result and "安全" in result, f"重构结果不符合预期: {result}"

def test_no_reformulation_needed():
    """测试不需要重构的情况"""
    conversation_id = str(uuid.uuid4())
    
    # 测试明确的问题
    result = query_reformulation_service.reformulate_query("比特币现在的价格是多少？", conversation_id, {"variant": "zh-hans"})
    assert result == "比特币现在的价格是多少？", "不应该重构明确的问题"
    
    # 测试没有历史记录的情况
    new_conversation_id = str(uuid.uuid4())
    result = query_reformulation_service.reformulate_query("它是什么？", new_conversation_id, {"variant": "zh-hans"})
    assert result == "它是什么？", "没有历史记录时不应该重构"

def test_language_consistency():
    """测试语言一致性"""
    conversation_id = str(uuid.uuid4())
    
    # 简体中文对话
    chat_history_integration.save_user_message(conversation_id, "智能合约是什么？")
    chat_history_integration.save_assistant_message(conversation_id, "智能合约是在区块链上自动执行的程序。")
    
    # 测试保持简体中文
    result = query_reformulation_service.reformulate_query("它有什么用？", conversation_id, {"variant": "zh-hans"})
    assert "智能合约" in result and "用" in result, f"重构结果不符合预期: {result}"
    
    # 繁体中文对话
    conversation_id = str(uuid.uuid4())
    chat_history_integration.save_user_message(conversation_id, "智能合約是什麼？")
    chat_history_integration.save_assistant_message(conversation_id, "智能合約是在區塊鏈上自動執行的程序。")
    
    # 测试保持繁体中文
    result = query_reformulation_service.reformulate_query("它有什麼用？", conversation_id, {"variant": "zh-hant"})
    assert "智能合約" in result and "用" in result, f"重構結果不符合預期: {result}"

if __name__ == "__main__":
    # 运行所有测试
    pytest.main([__file__, "-v"])

