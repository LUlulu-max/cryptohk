from typing import List, Dict, Any
import time
import os
from dotenv import load_dotenv

from src.ingestion.embeddings import VectorStore

# Load environment variables
load_dotenv("config/.env")


class RAGRetriever:
    """Retrieval component for RAG system."""
    
    def __init__(self):
        self.vector_store = VectorStore()
    
    def retrieve(self, query: str, n_results: int = None) -> List[Dict[str, Any]]:
        """Retrieve relevant documents for a query."""
        start_time = time.time()
        
        try:
            if n_results is None:
                n_results = int(os.getenv("MAX_RETRIEVED_DOCS", "5"))
            
            # Perform similarity search
            results = self.vector_store.search(query, n_results)
            
            duration = time.time() - start_time
            
            # Filter results by relevance threshold
            filtered_results = []
            for result in results:
                score = result.get("score", 0)
                if score > 0.3:  # Minimum relevance threshold
                    filtered_results.append(result)
            
            return filtered_results
            
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []
    
    def get_retriever_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        return self.vector_store.get_collection_stats()


class QueryProcessor:
    """Process and enhance user queries."""
    
    @staticmethod
    def preprocess_query(query: str) -> str:
        """Preprocess user query for better retrieval."""
        # Clean the query
        query = query.strip()
        
        # Expand common crypto abbreviations for better matching
        expansions = {
            "btc": "bitcoin",
            "eth": "ethereum",
            "defi": "decentralized finance",
            "nft": "non-fungible token",
            "dao": "decentralized autonomous organization",
            "dex": "decentralized exchange",
            "cex": "centralized exchange",
            "pow": "proof of work",
            "pos": "proof of stake",
            "smart contract": "smart contracts blockchain",
            "yield farming": "yield farming defi liquidity",
            "staking": "staking cryptocurrency rewards",
            "mining": "cryptocurrency mining blockchain",
        }
        
        query_lower = query.lower()
        for abbrev, expansion in expansions.items():
            if abbrev in query_lower:
                query = query_lower.replace(abbrev, expansion)
        
        return query
    
    @staticmethod
    def generate_search_variants(query: str) -> List[str]:
        """Generate query variants for better retrieval."""
        variants = [query]
        
        # Add cryptocurrency-specific context
        crypto_contexts = [
            f"{query} cryptocurrency",
            f"{query} blockchain",
            f"{query} crypto technology",
            f"{query} decentralized"
        ]
        
        # Add only non-redundant variants
        for variant in crypto_contexts:
            if not any(word in query.lower() for word in variant.split()[1:]):
                variants.append(variant)
        
        return variants[:3]  # Limit to avoid too many searches


class ReRanker:
    """Re-rank retrieved documents based on query relevance."""
    
    @staticmethod
    def rerank_results(
        query: str, 
        results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Re-rank results based on additional criteria."""
        if not results:
            return results
        
        # Simple scoring based on content relevance
        query_terms = set(query.lower().split())
        
        for result in results:
            content = result.get("content", "").lower()
            metadata = result.get("metadata", {})
            
            # Base score from similarity search
            base_score = result.get("score", 0)
            
            # Boost for query term matches in content
            term_matches = sum(1 for term in query_terms if term in content)
            term_boost = min(term_matches * 0.1, 0.3)
            
            # Boost for document type relevance
            doc_type_boost = 0
            doc_type = metadata.get("document_type", "")
            if doc_type in ["whitepaper", "research"]:
                doc_type_boost = 0.1
            elif doc_type in ["tutorial", "guide"]:
                doc_type_boost = 0.05
            
            # Recency boost (if year available)
            recency_boost = 0
            year = metadata.get("year")
            if year and year >= 2020:
                recency_boost = min((year - 2020) * 0.02, 0.1)
            
            # Calculate final score
            final_score = base_score + term_boost + doc_type_boost + recency_boost
            result["score"] = min(final_score, 1.0)  # Cap at 1.0
        
        # Sort by final score
        return sorted(results, key=lambda x: x.get("score", 0), reverse=True)
