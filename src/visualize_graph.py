from src.agents.rag_agent import RAGAgent
import matplotlib.pyplot as plt

def visualize_agent_graph():
    """Visualize the agent graph."""
    agent = RAGAgent()
    
    print("Generating graph visualization...")
    image_data = agent.visualize_graph()
    
    if image_data:
        with open("agent_graph.png", "wb") as f:
            f.write(image_data)
        print("Graph saved to agent_graph.png")
    
    # Print graph structure
    print("\nGraph Structure:")
    print("-" * 40)
    print("Entry point: analyze_query")
    print("Nodes:")
    print("  1. analyze_query -> search_documents")
    print("  2. search_documents -> generate_answer")
    print("  3. generate_answer -> evaluate_answer")
    print("  4. evaluate_answer -> (continue or end)")
    print("Conditional edge: if answer not satisfactory and iterations < 3, go to search_documents")

if __name__ == "__main__":
    visualize_agent_graph()
