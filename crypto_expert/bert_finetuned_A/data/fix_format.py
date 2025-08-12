import json
import os

def fix_jsonl_format(input_file, output_file):
    """
    完全统一JSONL文件格式，将所有记录都改为text和label字段
    """
    unified_data = []
    
    with open(input_file, 'r', encoding='utf-8-sig') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
                
            try:
                data = json.loads(line)
                
                # 确保所有记录都有text和label字段
                if 'message' in data:
                    # 将message改为text
                    data['text'] = data.pop('message')
                elif 'text' not in data:
                    print(f"警告：第{line_num}行缺少text字段")
                    continue
                
                if 'classification' in data:
                    # 将classification改为label
                    data['label'] = data.pop('classification')
                elif 'label' not in data:
                    print(f"警告：第{line_num}行缺少label字段")
                    continue
                
                # 只保留text和label字段
                cleaned_data = {
                    'text': data['text'],
                    'label': data['label']
                }
                
                unified_data.append(cleaned_data)
                
            except json.JSONDecodeError as e:
                print(f"警告：第{line_num}行JSON解析错误: {e}")
                continue
    
    # 写入统一格式的文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for data in unified_data:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    print(f"处理完成！")
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print(f"处理了 {len(unified_data)} 条记录")

if __name__ == "__main__":
    input_file = "classified_messages.jsonl"
    output_file = "classified_messages_fixed.jsonl"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：找不到输入文件 {input_file}")
        exit(1)
    
    fix_jsonl_format(input_file, output_file) 