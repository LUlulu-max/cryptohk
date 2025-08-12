import json
import os

def update_class_indices():
    file_path = 'crypto_expert/bert_finetuned_B/31_class_classification_results.json'
    
    print(f"Reading file: {file_path}")
    
    # Read the JSON file
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Successfully loaded JSON with {len(data['classifications'])} classifications")
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    # Counter for tracking changes
    changes_made = 0
    
    # Process each classification entry
    for i, classification in enumerate(data['classifications']):
        current_index = classification['new_class_index']
        
        # If the index is >= 15, decrement it by 1
        if current_index > 14:
            old_index = current_index
            classification['new_class_index'] = current_index - 1
            changes_made += 1
            print(f"Entry {i+1}: Updated index {old_index} -> {current_index - 1}")
    
    print(f"\nTotal changes made: {changes_made}")
    
    # Write the updated data back to the file
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print("File updated successfully!")
        
        # Verify the changes
        print("\nVerifying changes...")
        with open(file_path, 'r', encoding='utf-8') as f:
            verify_data = json.load(f)
        
        # Check a few entries to verify
        for i in range(min(10, len(verify_data['classifications']))):
            entry = verify_data['classifications'][i]
            print(f"Entry {i+1}: new_class_index = {entry['new_class_index']}")
            
    except Exception as e:
        print(f"Error writing file: {e}")

if __name__ == "__main__":
    update_class_indices() 