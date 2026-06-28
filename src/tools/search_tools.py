from langchain_core.tools import tool
from src.vector_store import VectorStore
from typing import List, Dict

class SearchTools:
    def __init__(self):
        self.vector_store = VectorStore()
        self.vector_store.load_existing()
    
    def _search_documents_impl(self, query: str) -> str:
        """Search the document database for information related to the query."""
        results = self.vector_store.search(query, k=5)
        
        if not results:
            return "No relevant documents found."
        
        formatted_results = []
        for i, doc in enumerate(results, 1):
            formatted_results.append(f"[{i}] {doc.page_content}")
        
        return "\n\n".join(formatted_results)
    
    @tool
    def search_documents_tool(self, query: str) -> str:
        """Tool: Search the document database for information related to the query."""
        return self._search_documents_impl(query)
    
    def _search_with_context_impl(self, query: str) -> str:
        """Search and provide context-rich results."""
        results = self.vector_store.search_with_score(query, k=3)
        
        if not results:
            return "No relevant documents found."
        
        output = []
        for doc, score in results:
            output.append(f"Relevance Score: {score:.2f}")
            output.append(f"Content: {doc.page_content}")
            output.append("-" * 50)
        
        return "\n".join(output)
    
    @tool
    def search_with_context_tool(self, query: str) -> str:
        """Tool: Search and provide context-rich results."""
        return self._search_with_context_impl(query)
