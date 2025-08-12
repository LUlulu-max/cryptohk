from abc import ABC, abstractmethod
from typing import List, Iterator
import os
from pathlib import Path

import PyPDF2
import docx
import markdown

from src.models.schemas import Document
from src.utils.text_processing import clean_text, extract_metadata_from_filename


class DocumentLoader(ABC):
    """Abstract base class for document loaders."""
    
    @abstractmethod
    def load(self, file_path: str) -> Iterator[Document]:
        """Load documents from file path."""
        pass


class PDFLoader(DocumentLoader):
    """Load PDF documents."""
    
    def load(self, file_path: str) -> Iterator[Document]:
        """Load PDF document."""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                full_text = ""
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():
                        full_text += f"\n{text}"
                
                if full_text.strip():
                    metadata = extract_metadata_from_filename(os.path.basename(file_path))
                    metadata.update({
                        "source_type": "pdf",
                        "file_path": file_path,
                        "pages": len(pdf_reader.pages)
                    })
                    
                    yield Document(
                        content=clean_text(full_text),
                        metadata=metadata,
                        source=file_path
                    )
        except Exception as e:
            print(f"Error loading PDF {file_path}: {e}")


class TextLoader(DocumentLoader):
    """Load plain text documents."""
    
    def load(self, file_path: str) -> Iterator[Document]:
        """Load text document."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
                
                if content.strip():
                    metadata = extract_metadata_from_filename(os.path.basename(file_path))
                    metadata.update({
                        "source_type": "text",
                        "file_path": file_path
                    })
                    
                    yield Document(
                        content=clean_text(content),
                        metadata=metadata,
                        source=file_path
                    )
        except Exception as e:
            print(f"Error loading text file {file_path}: {e}")



class DocxLoader(DocumentLoader):
    """Load DOCX documents."""
    
    def load(self, file_path: str) -> Iterator[Document]:
        """Load DOCX document."""
        try:
            doc = docx.Document(file_path)
            full_text = ""
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    full_text += f"\n{paragraph.text}"
            
            if full_text.strip():
                metadata = extract_metadata_from_filename(os.path.basename(file_path))
                metadata.update({
                    "source_type": "docx",
                    "file_path": file_path,
                    "paragraphs": len(doc.paragraphs)
                })
                
                yield Document(
                    content=clean_text(full_text),
                    metadata=metadata,
                    source=file_path
                )
        except Exception as e:
            print(f"Error loading DOCX file {file_path}: {e}")




class DirectoryLoader:
    """Load documents from a directory."""
    
    def __init__(self):
        self.loaders = {
            '.pdf': PDFLoader(),
            '.txt': TextLoader(),
            '.docx': DocxLoader(),
        }
    
    def load(self, directory_path: str) -> Iterator[Document]:
        """Load all supported documents from directory."""
        directory = Path(directory_path)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        for file_path in directory.rglob('*'):
            if file_path.is_file():
                file_extension = file_path.suffix.lower()
                
                if file_extension in self.loaders:
                    loader = self.loaders[file_extension]
                    yield from loader.load(str(file_path))
    
    def load_file(self, file_path: str) -> Iterator[Document]:
        """Load a single file."""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_extension = path.suffix.lower()
        
        if file_extension in self.loaders:
            loader = self.loaders[file_extension]
            yield from loader.load(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
