import json
import requests
import time
from typing import List, Dict

class textClassifier:
    def __init__(self, base_url="http://localhost:11434", model="gemma3:latest"):
        """
        Initialize the text classifier with Ollama
        
        Args:
            base_url: Base URL for Ollama API
            model: Model name to use for classification
        """
        self.base_url = base_url
        self.api_url = f"{base_url}/api/generate"
        self.model = model
        self.classification_prompt = """You are a customer service text classifier for a cryptocurrency company. 
Classify the following text into exactly ONE of these categories by responding with ONLY the number (0, 1, 2, or 3):

0 - Company Info: 问公司、地址、服务、营业时间等
1 - Rate/Exchange/Booking: 涉及金额、汇率、预约等
2 - Ignorable: 问候、感谢等
3 - AI Required: 需要AI生成答案的复杂问题

text to classify: "{text}"

Respond with ONLY the number (0, 1, 2, or 3):"""

    def classify_text(self, text: str) -> int:
        """
        Classify a single text using Gemma3
        
        Args:
            text: The text text to classify
            
        Returns:
            int: Classification category (0, 1, 3, or 4)
        """
        prompt = self.classification_prompt.format(text=text.strip())
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temperature for consistent classification
                "top_p": 0.8,
                "top_k": 10,
                "repeat_penalty": 1.1,
                "num_predict": 10  # We only need a single digit
            }
        }
        
        try:
            response = requests.post(self.api_url, json=payload, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            classification_text = result.get('response', '').strip()
            
            # Extract the number from the response
            for char in classification_text:
                if char in ['0', '1', '2', '3']:
                    return int(char)
            
            # If no valid classification found, default to 4 (AI required)
            print(f"Warning: Could not parse classification '{classification_text}' for text: {text[:50]}...")
            return 3
            
        except requests.exceptions.RequestException as e:
            print(f"Error calling Gemma API: {e}")
            return 3  # Default to AI required on error
        except Exception as e:
            print(f"Unexpected error: {e}")
            return 3

    def classify_texts_from_file(self, input_file: str, output_file: str, batch_size: int = 50):
        """
        Classify all texts from a JSONL file and save results
        
        Args:
            input_file: Path to input JSONL file with texts
            output_file: Path to output JSONL file with classifications
            batch_size: Number of texts to process before saving checkpoint
        """
        classified_texts = []
        processed_count = 0
        
        # Classification counts
        category_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        
        print(f"Starting classification of texts from {input_file}")
        print("Categories:")
        print("0 - Company Info")
        print("1 - Rate/Exchange/Booking")
        print("2 - Ignorable")
        print("3 - AI Required")
        print("-" * 50)
        
        try:
            with open(input_file, 'r', encoding='utf-8') as infile:
                for line_num, line in enumerate(infile, 1):
                    try:
                        data = json.loads(line.strip())
                        text = data.get('text', '')
                        
                        if not text.strip():
                            print(f"Skipping empty text on line {line_num}")
                            continue
                        
                        # Classify the text
                        print(f"Classifying text {line_num}: {text[:60]}...")
                        classification = self.classify_text(text)
                        category_counts[classification] += 1
                        
                        # Create classified data
                        classified_data = {
                            "text": text,
                            "classification": classification,
                        }
                        
                        classified_texts.append(classified_data)
                        processed_count += 1
                        
                        print(f"  → Classification: {classification}")
                        
                        # Save checkpoint every batch_size texts
                        if processed_count % batch_size == 0:
                            self._save_checkpoint(classified_texts, output_file, processed_count)
                        
                        # Small delay to avoid overwhelming the API
                        time.sleep(0.1)
                        
                    except json.JSONDecodeError:
                        print(f"Warning: Skipping invalid JSON on line {line_num}")
                        continue
                    except KeyboardInterrupt:
                        print("\nInterrupted by user. Saving current progress...")
                        break
        
        except FileNotFoundError:
            print(f"Error: Input file '{input_file}' not found")
            return
        
        # Save final results
        self._save_final_results(classified_texts, output_file, category_counts, processed_count)

    def _save_checkpoint(self, texts: List[Dict], output_file: str, count: int):
        """Save a checkpoint of classified texts"""
        checkpoint_file = f"{output_file}.checkpoint"
        with open(checkpoint_file, 'w', encoding='utf-8') as outfile:
            for msg in texts:
                outfile.write(json.dumps(msg, ensure_ascii=False) + '\n')
        print(f"  Checkpoint saved: {count} texts processed")

    def _save_final_results(self, texts: List[Dict], output_file: str, counts: Dict, total: int):
        """Save final classification results and print summary"""
        with open(output_file, 'w', encoding='utf-8') as outfile:
            for msg in texts:
                outfile.write(json.dumps(msg, ensure_ascii=False) + '\n')
        
        print(f"\nClassification complete!")
        print(f"Total texts processed: {total}")
        print(f"Results saved to: {output_file}")
        print("\nClassification summary:")
        print(f"0 - Company Info: {counts[0]} ({counts[0]/total*100:.1f}%)")
        print(f"1 - Rate/Exchange/Booking: {counts[1]} ({counts[1]/total*100:.1f}%)")
        print(f"2 - Ignorable: {counts[2]} ({counts[2]/total*100:.1f}%)")
        print(f"3 - AI Required: {counts[3]} ({counts[3]/total*100:.1f}%)")

def main():
    # Configuration
    input_file = "formatted_texts.jsonl"
    output_file = "classified_texts.jsonl"
    
    # Initialize classifier
    classifier = textClassifier()
    
    # Test connection to Ollama first
    print("Testing connection to Ollama...")
    test_classification = classifier.classify_text("Hello, what are your exchange rates?")
    print(f"Test classification result: {test_classification}")
    
    if test_classification in [0, 1, 2, 3]:
        print("✓ Ollama connection successful!")
        print("\nStarting text classification...")
        classifier.classify_texts_from_file(input_file, output_file)
    else:
        print("✗ Error: Could not connect to Ollama. Please check your setup.")
        print("Make sure Ollama is running with: ollama serve")
        print("And gemma3 is installed with: ollama pull gemma3")

if __name__ == "__main__":
    main() 