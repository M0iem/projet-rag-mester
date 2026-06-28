import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Groq API
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "llama-3.1-8b-instant"  # Modèle rapide et gratuit
    
    # Embeddings locaux (gratuits)
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Paramètres
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    VECTOR_DB_PATH = "./docs/chroma_db"
    TEMPERATURE = 0.7
