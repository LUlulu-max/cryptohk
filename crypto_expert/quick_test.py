#!/usr/bin/env python3

import sys
import os
import datetime
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def ingest_documents():
    """Ingest documents into the knowledge base."""
    try:
        from src.ingestion.pipeline import IngestionPipeline
        
        # CONFIGURE YOUR DOCUMENT PATH HERE
        # Change this to the file you want to ingest
        document_path = "data/chatbot_corpus.txt"  # Change this filename as needed
        
        # Check if file exists
        if not os.path.exists(document_path):
            print(f"⚠️  Document not found: {document_path}")
            print("Please update the document_path in the ingest_documents() function")
            return False
        
        print(f"📥 Ingesting document: {document_path}")
        
        # Initialize and run ingestion
        pipeline = IngestionPipeline()
        result = pipeline.ingest_file(document_path)
        
        if result.success:
            print(f"✅ Document ingested successfully!")
            print(f"   📄 Documents processed: {result.documents_processed}")
            print(f"   🧩 Chunks created: {result.chunks_created}")
            return True
        else:
            print(f"❌ Document ingestion failed: {result.message}")
            return False
            
    except Exception as e:
        print(f"❌ Ingestion error: {e}")
        return False

def initialize_system():
    """Initialize the RAG system silently."""
    try:
        from src.rag.core import RAGSystem
        from src.models.schemas import ChatRequest, MessagePlatform
        rag_system = RAGSystem()
        return rag_system, ChatRequest, MessagePlatform
    except Exception as e:
        print(f"System initialization failed: {e}")
        print("Make sure Ollama is running and DeepSeek model is available:")
        print("  ollama serve")
        print("  ollama pull gemma3")
        return None, None, None

def log_response(question, response):
    """Log the question and response to test_responses.log"""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"""
                {'='*80}
                TIMESTAMP: {timestamp}
                QUESTION: {question}
                RESPONSE LENGTH: {len(response.response)} characters
                SOURCES: {', '.join(response.sources) if response.sources else 'None'}
                CONFIDENCE: {response.confidence if response.confidence else 'N/A'}

                FULL RESPONSE:
                {response.response.split('</think>')[-1]}
                {'='*80}

                """
    with open("test_responses.log", "a", encoding="utf-8") as log_file:
        log_file.write(log_entry)

def interactive_chat():
    """Interactive chat loop."""
    
    # INGESTION STEP (Comment out these lines when you don't need ingestion)
    print("🔄 Starting document ingestion...")
    # ingestion_success = ingest_documents()
    # if not ingestion_success:
    #     print("⚠️  Ingestion failed, but continuing with existing knowledge base...")
    # print()
    
    # Initialize system
    rag_system, ChatRequest, MessagePlatform = initialize_system()
    if not rag_system:
        return
    
    print("Crypto Expert Chatbot Ready!")
    print("Type 'quit', 'exit', or 'q' to end the session.")
    print("Responses are logged to test_responses.log")
    print("-" * 50)
    
    while True:
        try:
            # Get user input
            question = input("\nYou: ").strip()
            
            # Check for exit commands
            if question.lower() in ['quit', 'exit', 'q', '']:
                print("Goodbye!")
                break
            
            # Process the question
            request = ChatRequest(
                message=question,
                platform=MessagePlatform.API
            )
            
            response = rag_system.process_query(request)
            
            # Print only the response
            print(f"\nCryptoHK: {response.response.split('</think>')[-1]}\n")
            
            # Log to file
            log_response(question, response)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error processing question: {e}")

if __name__ == "__main__":
    interactive_chat()
