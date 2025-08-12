import json
import os

def extract_class_0_texts(input_file, output_file):
    """
    Extract texts with classification 0 from the input JSONL file
    and save them in a format suitable for BERT training.
    """
    class_0_texts = []
    total_texts = 0
    skipped_lines = 0
    
    print(f"Reading from: {input_file}")
    
    # Read the input file
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    data_point = json.loads(line)
                    total_texts += 1
                    
                    # Check if classification is 0
                    if data_point.get('classification') == 0:
                        class_0_texts.append({
                            'text': data_point['text'],
                            'label': 0
                        })
                        
                except json.JSONDecodeError as e:
                    print(f"Skipping line {line_num} due to JSON error: {e}")
                    skipped_lines += 1
                    continue
    
    print(f"Total texts processed: {total_texts}")
    print(f"texts with class 0: {len(class_0_texts)}")
    print(f"Skipped lines due to JSON errors: {skipped_lines}")
    
    # Save class 0 texts to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for text in class_0_texts:
            json.dump(text, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"Class 0 texts saved to: {output_file}")
    
    # Also create a simple text file with just the texts
    text_output_file = output_file.replace('.jsonl', '_text_only.txt')
    with open(text_output_file, 'w', encoding='utf-8') as f:
        for text in class_0_texts:
            f.write(text['text'] + '\n')
    
    print(f"Text-only version saved to: {text_output_file}")
    
    # Print some sample texts
    print(f"\nSample class 0 texts:")
    print("-" * 50)
    for i, text in enumerate(class_0_texts[:5]):
        print(f"{i+1}. {text['text']}")
    
    if len(class_0_texts) > 5:
        print(f"... and {len(class_0_texts) - 5} more texts")
    
    return class_0_texts

if __name__ == "__main__":
    # Define input and output file paths
    input_file = "crypto_expert/bert_finetuned_A/data/classified_texts.jsonl"
    output_file = "class_0_texts.jsonl"
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        print("Please make sure the file path is correct.")
        exit(1)
    
    # Extract class 0 texts
    extracted_texts = extract_class_0_texts(input_file, output_file)
    
    print(f"\nExtraction complete!")
    print(f"Found {len(extracted_texts)} texts with classification 0") 