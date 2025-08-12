from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def load_model(model_path="./dialogue_model/final"):
    """加载训练好的模型"""
    print(f"正在加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("模型加载完成！")
    return tokenizer, model

def generate_response(model, tokenizer, input_text, max_length=200, temperature=0.7):
    """生成回复"""
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 编码输入
    input_ids = tokenizer.encode(input_text + tokenizer.eos_token, return_tensors="pt").to(device)
    
    # 生成回复
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=input_ids.shape[1] + max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,  # 减少重复
        )
    
    # 解码输出
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # 提取回复部分（去掉输入部分）
    response = generated_text[len(input_text):].strip()
    if response.startswith(tokenizer.eos_token):
        response = response[len(tokenizer.eos_token):].strip()
    
    return response

def interactive_chat():
    """交互式聊天"""
    try:
        tokenizer, model = load_model()
        
        print("="*60)
        print("欢迎使用加密货币客服聊天机器人！")
        print("输入 'quit' 或 'exit' 退出")
        print("="*60)
        
        while True:
            user_input = input("\n您: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出']:
                print("再见！")
                break
            
            if not user_input:
                continue
            
            print("机器人正在思考...")
            response = generate_response(model, tokenizer, user_input)
            print(f"机器人: {response}")
            
    except FileNotFoundError:
        print("错误：找不到训练好的模型文件。请先运行训练脚本。")
    except Exception as e:
        print(f"发生错误: {str(e)}")

def test_examples():
    """测试预定义的例子"""
    try:
        tokenizer, model = load_model()
        
        test_examples = [
            "can I call you right now, I want to buy usdt?",
            "when the store closes?",
            "如果我没有钱包的话还能买usdt吗",
            "我怎么知道你的usdt是干净的呢",
            "what is KYC?",
            "請問喺8月1號之後，係你地公司，可唔可以交易到USDT?",
            "謝謝你",
            "Hi what payment method do you accept when buying hardware wallet?"
        ]
        
        print("="*60)
        print("测试生成效果:")
        print("="*60)
        
        for i, example in enumerate(test_examples, 1):
            print(f"\n[测试 {i}]")
            print(f"输入: {example}")
            response = generate_response(model, tokenizer, example)
            print(f"生成回复: {response}")
            print("-"*60)
            
    except FileNotFoundError:
        print("错误：找不到训练好的模型文件。请先运行训练脚本。")
    except Exception as e:
        print(f"发生错误: {str(e)}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "interactive":
        interactive_chat()
    else:
        test_examples() 