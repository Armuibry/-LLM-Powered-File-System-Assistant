"""
resume_rag.py — Document Processing Pipeline for RAG-based Resume Matching System

This module handles loading, chunking, embedding, and storing resume documents
in a vector database for semantic search and matching.
"""

import os
import re
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from datetime import datetime

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
import nltk
from nltk.tokenize import sent_tokenize

# Import existing file system tools
from fs_tools import read_file, list_files

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

@dataclass
class ResumeChunk:
    """Represents a chunk of resume text with metadata."""
    text: str
    section_type: str  # 'summary', 'skills', 'experience', 'education', 'other'
    chunk_index: int
    candidate_name: str
    resume_path: str
    metadata: Dict[str, Any]

class ResumeProcessor:
    """Handles resume loading, chunking, and processing."""
    
    def __init__(self, resumes_dir: str = "resumes"):
        self.resumes_dir = Path(resumes_dir)
        self.section_patterns = {
            'summary': r'^(SUMMARY|OBJECTIVE|PROFILE|ABOUT|PROFESSIONAL SUMMARY)',
            'skills': r'^(SKILLS|TECHNICAL SKILLS|COMPETENCIES|EXPERTISE|TECHNOLOGIES)',
            'experience': r'^(EXPERIENCE|WORK EXPERIENCE|PROFESSIONAL EXPERIENCE|EMPLOYMENT|CAREER)',
            'education': r'^(EDUCATION|ACADEMIC|QUALIFICATIONS|DEGREES|UNIVERSITY)',
        }
    
    def load_all_resumes(self) -> List[Dict[str, Any]]:
        """Load all resume files from the resumes directory."""
        if not self.resumes_dir.exists():
            raise FileNotFoundError(f"Resumes directory not found: {self.resumes_dir}")
        
        resumes = []
        resume_files = list_files(str(self.resumes_dir))
        
        for file_info in resume_files:
            if 'error' in file_info:
                continue
                
            file_path = file_info['path']
            result = read_file(file_path)
            
            if result.get('success'):
                resumes.append({
                    'path': file_path,
                    'name': Path(file_path).stem,
                    'content': result['content'],
                    'metadata': result['metadata']
                })
        
        return resumes
    
    def extract_candidate_name(self, content: str, file_name: str) -> str:
        """Extract candidate name from resume content or filename."""
        lines = content.strip().split('\n')
        
        # Try to find name in first few lines (usually at the top)
        for i, line in enumerate(lines[:5]):
            line = line.strip()
            # Skip empty lines and common headers
            if not line or line.upper() in ['SUMMARY', 'OBJECTIVE', 'PROFILE']:
                continue
            
            # Check if line looks like a name (all caps or title case, no numbers)
            if (line.isupper() or line.istitle()) and not any(char.isdigit() for char in line):
                # Remove common suffixes
                name = re.sub(r'\s+(RESUME|CV|CURRICULUM\s+VITAE).*$', '', line, flags=re.IGNORECASE)
                if len(name.split()) >= 2 and len(name) < 50:
                    return name.strip()
        
        # Fallback to filename
        name = file_name.replace('resume_', '').replace('_', ' ').title()
        return re.sub(r'\s+(Resume|Cv).*$', '', name, flags=re.IGNORECASE).strip()
    
    def chunk_resume(self, resume: Dict[str, Any]) -> List[ResumeChunk]:
        """Chunk a resume into sections while preserving structure."""
        content = resume['content']
        file_path = resume['path']
        candidate_name = self.extract_candidate_name(content, resume['name'])
        
        # Split content into lines and identify sections
        lines = content.split('\n')
        chunks = []
        current_section = 'other'
        current_section_lines = []
        chunk_index = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if this line starts a new section
            section_found = False
            for section_type, pattern in self.section_patterns.items():
                if re.match(pattern, line, re.IGNORECASE):
                    # Save previous section if it exists
                    if current_section_lines:
                        chunk_text = '\n'.join(current_section_lines)
                        if chunk_text.strip():
                            chunks.append(ResumeChunk(
                                text=chunk_text,
                                section_type=current_section,
                                chunk_index=chunk_index,
                                candidate_name=candidate_name,
                                resume_path=file_path,
                                metadata={
                                    'line_count': len(current_section_lines),
                                    'char_count': len(chunk_text)
                                }
                            ))
                            chunk_index += 1
                    
                    current_section = section_type
                    current_section_lines = [line]
                    section_found = True
                    break
            
            if not section_found:
                current_section_lines.append(line)
        
        # Don't forget the last section
        if current_section_lines:
            chunk_text = '\n'.join(current_section_lines)
            if chunk_text.strip():
                chunks.append(ResumeChunk(
                    text=chunk_text,
                    section_type=current_section,
                    chunk_index=chunk_index,
                    candidate_name=candidate_name,
                    resume_path=file_path,
                    metadata={
                        'line_count': len(current_section_lines),
                        'char_count': len(chunk_text)
                    }
                ))
        
        return chunks
    
    def extract_metadata(self, chunks: List[ResumeChunk]) -> Dict[str, Any]:
        """Extract structured metadata from resume chunks."""
        metadata = {
            'skills': [],
            'experience_years': 0,
            'education': [],
            'total_chunks': len(chunks)
        }
        
        # Extract skills from skills section
        skills_chunks = [c for c in chunks if c.section_type == 'skills']
        for chunk in skills_chunks:
            # Look for comma-separated skills, bullet points, etc.
            skills_text = chunk.text.upper()
            # Common skill patterns
            skills = re.findall(r'\b(PYTHON|JAVA|JAVASCRIPT|SQL|MONGODB|REACT|NODE\.?JS|AWS|DOCKER|KUBERNETES|GIT|MACHINE\s+LEARNING|DEEP\s+LEARNING|TENSORFLOW|PYTORCH|SCIKIT-LEARN|PANDAS|NUMPY|FLASK|DJANGO|ANGULAR|VUE|HTML|CSS|LINUX|UNIX|CI/CD|DEVOPS|AGILE|SCRUM)\b', skills_text)
            metadata['skills'].extend(skills)
        
        metadata['skills'] = list(set(metadata['skills']))  # Remove duplicates
        
        # Extract experience years from experience section
        exp_chunks = [c for c in chunks if c.section_type == 'experience']
        for chunk in exp_chunks:
            # Look for year patterns like "2020 - Present" or "3 years"
            year_ranges = re.findall(r'(\d{4})\s*[-–—]\s*(\d{4}|PRESENT|CURRENT)', chunk.text, re.IGNORECASE)
            for start_year, end_year in year_ranges:
                start = int(start_year)
                if end_year.upper() in ['PRESENT', 'CURRENT']:
                    end = datetime.now().year
                else:
                    end = int(end_year)
                metadata['experience_years'] += max(0, end - start)
            
            # Also look for explicit year mentions
            year_mentions = re.findall(r'(\d+)\s+(?:years?|yrs?)', chunk.text, re.IGNORECASE)
            for years in year_mentions:
                metadata['experience_years'] = max(metadata['experience_years'], int(years))
        
        # Extract education from education section
        edu_chunks = [c for c in chunks if c.section_type == 'education']
        for chunk in edu_chunks:
            # Look for degree patterns
            degrees = re.findall(r'(B\.?S\.?|M\.?S\.?|BACHELOR|MASTER|PH\.?D\.?|MBA|ASSOCIATE)', chunk.text, re.IGNORECASE)
            metadata['education'].extend([d.upper().replace('.', '') for d in degrees])
        
        metadata['education'] = list(set(metadata['education']))  # Remove duplicates
        
        return metadata

class EmbeddingGenerator:
    """Handles embedding generation for resume chunks."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def generate_embeddings(self, chunks: List[ResumeChunk]) -> np.ndarray:
        """Generate embeddings for a list of resume chunks."""
        texts = [chunk.text for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings

class VectorDatabase:
    """Handles ChromaDB operations for storing and retrieving resume embeddings."""
    
    def __init__(self, collection_name: str = "resume_chunks", persist_directory: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Resume chunks for semantic search"}
        )
    
    def store_chunks(self, chunks: List[ResumeChunk], embeddings: np.ndarray, metadata_list: List[Dict[str, Any]]):
        """Store resume chunks and their embeddings in ChromaDB."""
        ids = []
        documents = []
        metadatas = []
        
        for i, (chunk, embedding, extra_metadata) in enumerate(zip(chunks, embeddings, metadata_list)):
            chunk_id = f"{chunk.candidate_name}_{chunk.chunk_index}_{i}"
            
            # Combine chunk metadata with extra metadata
            combined_metadata = {
                'candidate_name': chunk.candidate_name,
                'resume_path': chunk.resume_path,
                'section_type': chunk.section_type,
                'chunk_index': chunk.chunk_index,
                **chunk.metadata,
                **extra_metadata
            }
            
            # Filter out empty lists and ensure valid metadata for ChromaDB
            filtered_metadata = {}
            for key, value in combined_metadata.items():
                if isinstance(value, list):
                    if value:  # Only include non-empty lists
                        filtered_metadata[key] = value
                elif value is not None:  # Only include non-None values
                    filtered_metadata[key] = value
            
            ids.append(chunk_id)
            documents.append(chunk.text)
            metadatas.append(filtered_metadata)
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings.tolist()
        )
    
    def search_similar(self, query_embedding: np.ndarray, n_results: int = 10) -> Dict[str, Any]:
        """Search for similar resume chunks based on query embedding."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            include=['documents', 'metadatas', 'distances']
        )
        return results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the stored collection."""
        count = self.collection.count()
        return {
            'total_chunks': count,
            'collection_name': self.collection_name
        }

class ResumeRAGSystem:
    """Main RAG system that coordinates all components."""
    
    def __init__(self, resumes_dir: str = "resumes", model_name: str = "all-MiniLM-L6-v2"):
        self.processor = ResumeProcessor(resumes_dir)
        self.embedding_generator = EmbeddingGenerator(model_name)
        self.vector_db = VectorDatabase()
    
    def process_and_store_resumes(self, force_reprocess: bool = False) -> Dict[str, Any]:
        """Process all resumes and store them in the vector database."""
        print("Loading resumes...")
        resumes = self.processor.load_all_resumes()
        
        if not resumes:
            return {"success": False, "error": "No resumes found"}
        
        print(f"Found {len(resumes)} resumes")
        
        all_chunks = []
        all_metadata = []
        
        for resume in resumes:
            print(f"Processing {resume['name']}...")
            chunks = self.processor.chunk_resume(resume)
            metadata = self.processor.extract_metadata(chunks)
            
            all_chunks.extend(chunks)
            all_metadata.extend([metadata] * len(chunks))
        
        print(f"Generated {len(all_chunks)} chunks")
        
        # Generate embeddings
        print("Generating embeddings...")
        embeddings = self.embedding_generator.generate_embeddings(all_chunks)
        
        # Store in vector database
        print("Storing in vector database...")
        self.vector_db.store_chunks(all_chunks, embeddings, all_metadata)
        
        stats = self.vector_db.get_collection_stats()
        
        return {
            "success": True,
            "resumes_processed": len(resumes),
            "chunks_generated": len(all_chunks),
            "vector_db_stats": stats
        }
    
    def search_resumes(self, query: str, n_results: int = 10) -> Dict[str, Any]:
        """Search resumes based on a query."""
        query_embedding = self.embedding_generator.model.encode([query])
        results = self.vector_db.search_similar(query_embedding[0], n_results)
        
        return {
            "query": query,
            "results": results
        }

if __name__ == "__main__":
    # Example usage
    rag_system = ResumeRAGSystem()
    
    # Process and store resumes
    result = rag_system.process_and_store_resumes()
    print("Processing result:", result)
    
    # Example search
    if result.get("success"):
        search_result = rag_system.search_resumes("Python machine learning experience", n_results=5)
        print("\nSearch results:")
        for i, (doc, metadata, distance) in enumerate(zip(
            search_result["results"]["documents"][0],
            search_result["results"]["metadatas"][0], 
            search_result["results"]["distances"][0]
        )):
            print(f"\n{i+1}. {metadata['candidate_name']} (similarity: {1-distance:.3f})")
            print(f"   Section: {metadata['section_type']}")
            print(f"   Excerpt: {doc[:100]}...")
