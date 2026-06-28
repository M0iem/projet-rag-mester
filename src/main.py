import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_processor import DocumentProcessor
from src.vector_store import VectorStore
from src.agents.rag_agent import RAGAgent
import time
import json

def setup_database():
    """Initialize the document database."""
    print("Setting up document database...")
    
    processor = DocumentProcessor()
    vector_store = VectorStore()
    
    # Load documents
    doc_path = "./docs/tourism_info.txt"
    if os.path.exists(doc_path):
        documents = processor.load_documents_from_file(doc_path)
        chunks = processor.split_documents(documents)
        print(f"Loaded {len(documents)} documents, split into {len(chunks)} chunks")
        
        # Create vector store
        vector_store.create_from_documents(chunks)
        print("Vector store created successfully!")
    else:
        print(f"Document file not found at {doc_path}")
    
    return vector_store

def test_agent(agent, questions, question_type="simple"):
    """Test the agent with a set of questions."""
    results = []
    
    print(f"\n=== Testing {question_type.upper()} Questions ===\n")
    
    for i, question in enumerate(questions, 1):
        print(f"Question {i}: {question}")
        
        start_time = time.time()
        result = agent.run(question)
        end_time = time.time()
        
        response_time = end_time - start_time
        
        results.append({
            "question": question,
            "answer": result["answer"],
            "response_time": response_time,
            "iterations": result["iterations"],
            "type": question_type
        })
        
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Time: {response_time:.2f}s | Iterations: {result['iterations']}")
        print("-" * 80)
    
    return results

def main():
    """Main function to run the application."""
    print("=" * 60)
    print("RAG AGENTIC SYSTEM - TOURISM INFORMATION")
    print("=" * 60)
    
    # Setup database
    setup_database()
    
    # Initialize agent
    print("\nInitializing RAG Agent...")
    agent = RAGAgent()
    
    # === 10 QUESTIONS SIMPLES ===
    simple_questions = [
        "What is the best time to visit Marrakech?",
        "Where is the Hassan II Mosque located?",
        "What is Chefchaouen known for?",
        "What languages are spoken in Morocco?",
        "What is the currency of Morocco?",
        "What is the best time to visit Casablanca?",
        "What is the best time to visit Chefchaouen?",
        "What are the main attractions in Marrakech?",
        "What are the main attractions in Casablanca?",
        "What is the weather like in Morocco?"
    ]
    
    # === 10 QUESTIONS COMPLEXES ===
    complex_questions = [
        "I'm planning a 10-day trip to Morocco. I want to visit Casablanca, Marrakech, and Chefchaouen. What's the best itinerary and what should I see in each city?",
        "Compare the different cities in Morocco for tourism. Which city is best for culture, which for relaxation, and which for adventure activities?",
        "I'm interested in Moroccan architecture and history. Which sites should I visit in Fez and Marrakech, and what makes them historically significant?",
        "What are the must-see attractions in Morocco and when is the best time to visit each? Consider weather, crowds, and special events.",
        "Plan a cultural tour of Morocco including the best medinas, museums, and historical sites. Include practical tips for tourists.",
        "What are the best places to visit in Morocco for a family with children? Consider activities, safety, and family-friendly accommodations.",
        "How can I travel between the main cities of Morocco? Compare train, bus, and domestic flights. Which is most efficient for a tourist?",
        "What are the traditional Moroccan dishes I must try? Where can I find the best local cuisine in Casablanca, Marrakech, and Fez?",
        "What are the customs and etiquette I should know before visiting Morocco? Include dress code, greetings, and cultural sensitivities.",
        "Compare the different types of accommodations in Morocco: riads, hotels, and traditional guesthouses. Which is best for a tourist experience?"
    ]
    
    # Run tests
    simple_results = test_agent(agent, simple_questions, "simple")
    complex_results = test_agent(agent, complex_questions, "complex")
    
    # Save results
    all_results = simple_results + complex_results
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    avg_simple_time = sum(r["response_time"] for r in simple_results) / len(simple_results)
    avg_complex_time = sum(r["response_time"] for r in complex_results) / len(complex_results)
    
    print(f"Average response time - Simple questions: {avg_simple_time:.2f}s")
    print(f"Average response time - Complex questions: {avg_complex_time:.2f}s")
    print(f"Total questions answered: {len(all_results)}")
    print(f"Results saved to test_results.json")

if __name__ == "__main__":
    main()
