from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from src.config import Config
import os

class VectorStore:
    def __init__(self):
        # Utiliser des embeddings locaux gratuits
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL
        )
        self.vector_store = None
        self.persist_directory = Config.VECTOR_DB_PATH
    
    def create_from_documents(self, documents):
        """Create vector store from documents."""
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        self.vector_store.persist()
        return self.vector_store
    
    def load_existing(self):
        """Load existing vector store."""
        if os.path.exists(self.persist_directory):
            self.vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            return self.vector_store
        return None
    
    def search(self, query, k=5):
        """Search for similar documents."""
        if not self.vector_store:
            self.load_existing()
        if self.vector_store:
            return self.vector_store.similarity_search(query, k=k)
        return []
    
    def search_with_score(self, query, k=5):
        """Search with relevance scores."""
        if not self.vector_store:
            self.load_existing()
        if self.vector_store:
            return self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        return []
