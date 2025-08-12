import re
import json

def extract_whatsapp_texts(file_path):
    """
    提取WhatsApp聊天記錄並格式化為JSON
    根據發送者名稱區分question和response
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # 正則表達式匹配多種時間戳格式
    # 匹配: [] 發送人: 消息 或 [時間戳] 發送人: 消息
    text_pattern = r'\[([^\]]*)\] ([^:]+): (.*?)(?=\n\[|\Z)'
    matches = re.findall(text_pattern, content, re.DOTALL | re.MULTILINE)
    
    print(f"找到 {len(matches)} 條原始消息")
    
    # 解析所有消息
    all_texts = []
    for timestamp, sender, text in matches:
        text = text.strip()
        if not text:  # 跳過空消息
            continue
            
        # 判斷是否為Crypto HK的回復
        is_response = "Crypto HK 香港加密資產" in sender
        
        all_texts.append({
            "timestamp": timestamp,
            "sender": sender.strip(),
            "text": text,
            "is_response": is_response
        })
    
    print(f"有效消息數量: {len(all_texts)}")
    
    # 創建問答對
    formatted_data = []
    i = 0
    
    while i < len(all_texts):
        current_msg = all_texts[i]
        
        if current_msg["is_response"]:
            # 如果當前是回復，跳過（應該先有問題）
            i += 1
            continue
        
        # 當前是問題，收集所有連續的問題
        questions = []
        while i < len(all_texts) and not all_texts[i]["is_response"]:
            questions.append(all_texts[i]["text"])
            i += 1
        
        # 收集所有連續的回復
        responses = []
        while i < len(all_texts) and all_texts[i]["is_response"]:
            responses.append(all_texts[i]["text"])
            i += 1
        
        # 如果有問題和回復，創建問答對
        if questions and responses:
            combined_question = clean_text("\n".join(questions))
            combined_response = clean_text("\n".join(responses))
            
            if combined_question and combined_response:
                formatted_data.append({
                    "text": combined_question,
                    "reply": combined_response
                })
    
    return formatted_data

def clean_text(text):
    """
    清理消息內容，移除多余的空行和重複空格
    """
    if not text:
        return ""
    
    # 分割成行，移除空行
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    # 重新組合
    cleaned = '\n'.join(lines)
    
    # 移除多余的空格
    cleaned = re.sub(r' +', ' ', cleaned)
    
    return cleaned.strip()

def save_to_json(data, output_file):
    """
    將數據保存為JSONL格式
    """
    with open(output_file, 'w', encoding='utf-8') as file:
        for item in data:
            json.dump(item, file, ensure_ascii=False)
            file.write('\n')

def analyze_data_quality(data):
    """
    分析數據質量
    """
    if not data:
        print("沒有生成任何問答對")
        return
    
    print(f"\n數據質量分析:")
    print(f"總共問答對: {len(data)}")
    
    # 分析長度分布
    question_lengths = [len(item['text']) for item in data]
    reply_lengths = [len(item['reply']) for item in data]
    
    print(f"問題平均長度: {sum(question_lengths) / len(question_lengths):.1f} 字符")
    print(f"回復平均長度: {sum(reply_lengths) / len(reply_lengths):.1f} 字符")
    
    # 統計短內容
    short_questions = sum(1 for length in question_lengths if length < 10)
    short_replies = sum(1 for length in reply_lengths if length < 10)
    
    print(f"短問題 (<10字符): {short_questions} ({short_questions/len(data)*100:.1f}%)")
    print(f"短回復 (<10字符): {short_replies} ({short_replies/len(data)*100:.1f}%)")

def main():
    input_file = 'data.txt'
    output_file = 'formatted_texts.jsonl'
    
    try:
        print("開始處理WhatsApp聊天記錄...")
        
        # 提取並格式化消息
        formatted_texts = extract_whatsapp_texts(input_file)
        
        # 分析數據質量
        analyze_data_quality(formatted_texts)
        
        # 保存到文件
        save_to_json(formatted_texts, output_file)
        
        print(f"\n✅ 成功處理 {len(formatted_texts)} 條問答對")
        print(f"結果已保存到 {output_file}")
        
        # 顯示前幾個示例
        print("\n📝 前5個示例:")
        for i, item in enumerate(formatted_texts[:5]):
            print(f"\n--- 示例 {i+1} ---")
            print(f"❓ 問題: {item['text'][:150]}..." if len(item['text']) > 150 else f"❓ 問題: {item['text']}")
            print(f"💬 回復: {item['reply'][:150]}..." if len(item['reply']) > 150 else f"💬 回復: {item['reply']}")
            
    except FileNotFoundError:
        print(f"❌ 錯誤: 找不到文件 {input_file}")
    except Exception as e:
        print(f"❌ 處理過程中出現錯誤: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
