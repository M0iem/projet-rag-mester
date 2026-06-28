import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.rag_agent import RAGAgent
from src.vector_store import VectorStore
from src.document_processor import DocumentProcessor
import json

def test_individual_questions():
    """Test individual questions and analyze results."""
    agent = RAGAgent()
    
    test_cases = [
        ("What is the best time to visit Morocco?", "simple"),
        ("Tell me about the Hassan II Mosque in Casablanca.", "simple"),
        ("What can I do in Chefchaouen?", "simple"),
        ("I want to plan a week-long trip to Morocco visiting multiple cities. Suggest an itinerary.", "complex"),
        ("Compare the cultural experiences in Fez and Marrakech.", "complex")
    ]
    
    results = []
    
    for query, q_type in test_cases:
        print(f"\nTesting: {query}")
        result = agent.run(query)
        
        results.append({
            "query": query,
            "type": q_type,
            "answer": result["answer"],
            "iterations": result["iterations"]
        })
        
        print(f"Answer: {result['answer'][:150]}...")
        print(f"Iterations needed: {result['iterations']}")
    
    return results

if __name__ == "__main__":
    results = test_individual_questions()
