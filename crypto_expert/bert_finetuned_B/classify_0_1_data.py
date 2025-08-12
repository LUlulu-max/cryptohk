import json
import requests
import re
from typing import List, Dict, Tuple
import os

class OllamaGemmaClassifier:
    def __init__(self, model_name="gemma3", ollama_url="http://localhost:11434"):
        """
        Initialize Ollama Gemma 3 classifier for 25-class classification
        """
        self.model_name = model_name
        self.ollama_url = ollama_url
        
        # Define the 25 classes based on the provided classification
        self.classes = [
            "phone call",                    # 0
            "USDT Cleanliness Verification", # 1
            "USDT Source Verification",      # 2
            "Stablecoin Ordinance Impact",   # 3
            "Wallet Seed Phrase Management", # 4
            "Tainted USDT Handling",         # 5
            "Crypto Interest",               # 6
            "Wallet Transfer Guidance",      # 7
            "Account Opening Procedure",     # 8
            "Wallet Type Comparison",        # 9
            "24-hour Store Address",         # 10
            "Branch Locations and Operating Hours", # 11
            "Purchase Limit Clarification",  # 12
            "Trading Details",               # 13
            "Minimum Deposit Clarification", # 14
            "Volume Sale Inquiry",           # 15
            "Specific Coin Availability",    # 16
            "Transaction Fee",               # 17
            "Cryptocurrency Transaction Inquiry", # 18
            "Deposit Source Clarification",  # 19
            "Deposit and Withdrawal Services", # 20
            "Online Bank Transfer Inquiry",  # 21
            "Trading Process",               # 22
            "Wallet Setup",                  # 23
            "Payment Inquiry"                # 24
        ]
        
        print(f"Initialized Ollama Gemma 3 classifier with {len(self.classes)} classes")
        print(f"Using model: {model_name}")
        print(f"Ollama URL: {ollama_url}")
    
    def create_classification_prompt(self, text: str) -> str:
        """
        Create a prompt for Gemma 3 to classify the text into one of 25 classes
        """
        classes_str = "\n".join([f"{i}. {cls}" for i, cls in enumerate(self.classes)])
        
        prompt = f"""You are a customer service classifier for a cryptocurrency company. 
Your task is to classify customer inquiries into one of the following 25 categories:

{classes_str}

Please analyze the following customer message and respond with ONLY the category number (0-24) that best matches the intent:

Customer message: "{text}"

Category number:"""
        
        return prompt
    
    def classify_text(self, text: str) -> Tuple[int, str, float]:
        """
        Classify a single text into one of the 25 classes using Ollama
        
        Args:
            text: Input text to classify
            
        Returns:
            Tuple of (class_index, class_name, confidence)
        """
        prompt = self.create_classification_prompt(text)
        
        # Prepare request for Ollama
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temperature for more deterministic classification
                "num_predict": 10    # Limit response length
            }
        }
        
        try:
            # Make request to Ollama
            response = requests.post(f"{self.ollama_url}/api/generate", json=payload)
            response.raise_for_status()
            
            # Extract response text
            result = response.json()
            response_text = result.get('response', '').strip()
            
            # Extract class number from response
            try:
                # Look for a number in the response
                numbers = re.findall(r'\b(\d+)\b', response_text)
                if numbers:
                    class_num = int(numbers[0])
                    if 0 <= class_num <= 24:  # Changed to 0-24 range
                        class_index = class_num
                        class_name = self.classes[class_index]
                        # Simple confidence based on response clarity
                        confidence = 0.8 if len(response_text.strip()) <= 3 else 0.6
                        return class_index, class_name, confidence
            except (ValueError, IndexError):
                pass
            
            # Fallback: return "Payment Inquiry" as default (index 24)
            return 24, "Payment Inquiry", 0.5
            
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with Ollama: {e}")
            return 24, "Payment Inquiry", 0.5
    
    def load_0_1_data(self, file_path: str) -> List[Dict]:
        """
        Load data from 0_1_classes.jsonl file
        
        Args:
            file_path: Path to 0_1_classes.jsonl
            
        Returns:
            List of data entries
        """
        print(f"Loading data from {file_path}...")
        
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        entry = json.loads(line)
                        data.append(entry)
                    except json.JSONDecodeError as e:
                        print(f"Skipping line {line_num} due to JSON error: {e}")
                        continue
        
        print(f"Loaded {len(data)} entries from 0_1_classes.jsonl")
        return data
    
    def classify_0_1_data(self, file_path: str, output_file: str = None) -> Dict:
        """
        Classify all messages from 0_1_classes.jsonl into 25 classes
        
        Args:
            file_path: Path to 0_1_classes.jsonl
            output_file: Optional output file to save results
            
        Returns:
            Dictionary with classification results
        """
        # Load data
        data = self.load_0_1_data(file_path)
        
        # Extract texts
        texts = [entry['text'] for entry in data]
        original_labels = [entry['label'] for entry in data]
        
        print(f"Classifying {len(texts)} messages into 25 classes...")
        
        # Classify each text
        classifications = []
        for i, text in enumerate(texts):
            print(f"Classifying message {i+1}/{len(texts)}: {text[:50]}...")
            class_idx, class_name, confidence = self.classify_text(text)
            classifications.append((class_idx, class_name, confidence))
        
        # Prepare results
        results = {
            'total_messages': len(texts),
            'classifications': [],
            'class_distribution': {},
            'original_label_distribution': {}
        }
        
        # Count class distribution
        for i, (class_idx, class_name, confidence) in enumerate(classifications):
            results['classifications'].append({
                'text': texts[i],
                'original_label': original_labels[i],
                'new_class_index': class_idx,
                'new_class_name': class_name,
                'confidence': confidence
            })
            
            # Update new class distribution
            if class_name not in results['class_distribution']:
                results['class_distribution'][class_name] = 0
            results['class_distribution'][class_name] += 1
            
            # Update original label distribution
            if original_labels[i] not in results['original_label_distribution']:
                results['original_label_distribution'][original_labels[i]] = 0
            results['original_label_distribution'][original_labels[i]] += 1
        
        # Print summary
        print(f"\nClassification Summary:")
        print(f"Total messages classified: {len(texts)}")
        print(f"Original label distribution:")
        for label, count in sorted(results['original_label_distribution'].items()):
            percentage = (count / len(texts)) * 100
            print(f"  Label {label}: {count} ({percentage:.1f}%)")
        
        print(f"\nNew 25-class distribution:")
        sorted_classes = sorted(results['class_distribution'].items(), key=lambda x: x[1], reverse=True)
        for class_name, count in sorted_classes:
            percentage = (count / len(texts)) * 100
            print(f"  {class_name}: {count} ({percentage:.1f}%)")
        
        # Save results if output file specified
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to: {output_file}")
        
        return results

def main():
    """Main function to classify 0_1_classes.jsonl data using Ollama Gemma 3"""
    # Initialize classifier
    classifier = OllamaGemmaClassifier()
    
    # Define file paths
    input_file = "crypto_expert/bert_finetuned_B/data/0_1_classes.jsonl"
    output_file = "crypto_expert/bert_finetuned_B/25_class_classification_results.json"
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        print("Please make sure the file path is correct.")
        return
    
    # Check if Ollama is running
    try:
        response = requests.get("http://localhost:11434/api/tags")
        if response.status_code != 200:
            print("Error: Cannot connect to Ollama. Please make sure Ollama is running.")
            return
    except requests.exceptions.RequestException:
        print("Error: Cannot connect to Ollama. Please make sure Ollama is running on localhost:11434")
        return
    
    # Classify the data
    results = classifier.classify_0_1_data(input_file, output_file)
    
    print(f"\nClassification complete!")
    print(f"Processed {results['total_messages']} messages")
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    main() 