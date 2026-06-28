from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import Config
import os

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_documents_from_file(self, file_path):
        """Load documents from a text file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split by sections
        sections = content.split('\n\n')
        documents = []
        
        for section in sections:
            if section.strip():
                doc = Document(
                    page_content=section,
                    metadata={"source": os.path.basename(file_path)}
                )
                documents.append(doc)
        
        return documents
    
    def split_documents(self, documents):
        """Split documents into chunks."""
        return self.text_splitter.split_documents(documents)
