import json
import os

def extract_class_0_messages(input_file, output_file):
    """
    Extract messages with classification 0 from the input JSONL file
    and save them in a format suitable for BERT training.
    """
    class_0_messages = []
    total_messages = 0
    skipped_lines = 0
    
    print(f"Reading from: {input_file}")
    
    # Read the input file
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    data_point = json.loads(line)
                    total_messages += 1
                    
                    # Check if classification is 0
                    if data_point.get('classification') == 0:
                        class_0_messages.append({
                            'text': data_point['message'],
                            'label': 0
                        })
                    elif data_point.get('classification') == 1:
                        class_0_messages.append({
                            'text': data_point['message'],
                            'label': 1
                        })    
                except json.JSONDecodeError as e:
                    print(f"Skipping line {line_num} due to JSON error: {e}")
                    skipped_lines += 1
                    continue
    
    print(f"Total messages processed: {total_messages}")
    print(f"Messages with class 0: {len(class_0_messages)}")
    print(f"Skipped lines due to JSON errors: {skipped_lines}")
    
    # Save class 0 messages to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for message in class_0_messages:
            json.dump(message, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"Class 0 messages saved to: {output_file}")
    
    # Also create a simple text file with just the messages
    text_output_file = output_file.replace('.jsonl', '_text_only.txt')
    with open(text_output_file, 'w', encoding='utf-8') as f:
        for message in class_0_messages:
            f.write(message['text'] + '\n')
    
    print(f"Text-only version saved to: {text_output_file}")
    
    # Print some sample messages
    print(f"\nSample class 0 messages:")
    print("-" * 50)
    for i, message in enumerate(class_0_messages[:5]):
        print(f"{i+1}. {message['text']}")
    
    if len(class_0_messages) > 5:
        print(f"... and {len(class_0_messages) - 5} more messages")
    
    return class_0_messages

if __name__ == "__main__":
    # Define input and output file paths
    input_file = "crypto_expert/bert_finetuned_A/data/classified_messages.jsonl"
    output_file = "class_0_messages.jsonl"
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        print("Please make sure the file path is correct.")
        exit(1)
    
    # Extract class 0 messages
    extracted_messages = extract_class_0_messages(input_file, output_file)
    
    print(f"\nExtraction complete!")
    print(f"Found {len(extracted_messages)} messages with classification 0") 