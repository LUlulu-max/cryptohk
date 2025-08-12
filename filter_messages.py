import json

def filter_texts_only(input_file, output_file, max_length=500, remove_reply=True):
    """
    Filter texts by length and duplicates, keeping only texts
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        max_length: Maximum allowed text length (default: 500)
        remove_reply: If True, remove reply field completely. If False, empty it (default: True)
    """
    kept_count = 0
    removed_by_length = 0
    removed_by_duplicate = 0
    seen_texts = set()
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line_num, line in enumerate(infile, 1):
            try:
                data = json.loads(line.strip())
                text = data.get('text', '')
                text_length = len(text)
                
                # Check length
                if text_length > max_length:
                    removed_by_length += 1
                    print(f"Removed line {line_num} (length): {text_length} > {max_length}")
                    continue
                
                # Check for duplicate texts
                text_key = text.strip()
                if text_key in seen_texts:
                    removed_by_duplicate += 1
                    print(f"Removed line {line_num} (duplicate): text already seen")
                    continue
                
                # Keep this text
                seen_texts.add(text_key)
                
                # Create output data
                if remove_reply:
                    # Remove reply field completely
                    output_data = {"text": text}
                else:
                    # Keep reply field but empty it
                    output_data = {"text": text, "reply": ""}
                
                outfile.write(json.dumps(output_data, ensure_ascii=False) + '\n')
                kept_count += 1
                    
            except json.JSONDecodeError:
                print(f"Warning: Skipping invalid JSON on line {line_num}")
                removed_by_length += 1
    
    print(f"\nFiltering complete!")
    print(f"Kept: {kept_count} texts")
    print(f"Removed by length (> {max_length}): {removed_by_length} texts")
    print(f"Removed as duplicates: {removed_by_duplicate} texts")
    print(f"Total removed: {removed_by_length + removed_by_duplicate} texts")
    print(f"Reply field: {'removed completely' if remove_reply else 'emptied'}")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    # Filter the formatted_texts.jsonl file
    input_file = "formatted_texts.jsonl"
    output_file = "texts_only_filtered.jsonl"
    max_length = 1000
    
    # Set remove_reply=True to remove reply field completely
    # Set remove_reply=False to keep reply field but empty it
    remove_reply_field = True
    
    print(f"Filtering texts with length > {max_length} characters and removing duplicates...")
    print(f"Reply field will be: {'removed completely' if remove_reply_field else 'emptied'}")
    filter_texts_only(input_file, output_file, max_length, remove_reply_field) 