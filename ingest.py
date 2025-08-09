import os
import shutil
import uuid
import gc
import logging
from pathlib import Path
from typing import Generator, List, Dict, Optional, Tuple
import json
from dataclasses import dataclass

from git import Repo
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from tqdm import tqdm
import psutil

@dataclass
class Config:
    embed_model: str = "all-MiniLM-L6-v2"
    max_file_size_mb: float = 5.0
    chunk_size: int = 1000
    overlap: int = 100
    batch_size: int = 16  # Reduced for memory efficiency
    max_memory_usage: float = 0.8  # 80% of available RAM
    supported_exts: set = None
    excluded_exts: set = None
    excluded_filenames: set = None
    
    def __post_init__(self):
        if self.supported_exts is None:
            self.supported_exts = {'.py', '.js', '.jsx', '.ts', '.tsx', '.cs', '.html', '.css', '.json', '.md', '.txt', '.yml', '.yaml'}
        if self.excluded_exts is None:
            self.excluded_exts = {'.png', '.jpg', '.jpeg', '.gif', '.mp4', '.mp3', '.zip', '.exe', '.dll', '.so', '.pdf', '.lock', '.min.js', '.log', '.bin', '.pyc', '.pyo', '.class'}

        self.excluded_filenames = {"package-lock.json"}
class MemoryManager:
    """Monitor and manage memory usage during processing"""
    
    def __init__(self, max_usage_ratio: float = 0.8):
        self.max_usage_ratio = max_usage_ratio
        self.process = psutil.Process()
    
    def get_memory_usage(self) -> float:
        """Get current memory usage as ratio of total system memory"""
        return self.process.memory_percent() / 100.0
    
    def should_cleanup(self) -> bool:
        """Check if memory cleanup is needed"""
        return self.get_memory_usage() > self.max_usage_ratio
    
    def force_cleanup(self):
        """Force garbage collection"""
        gc.collect()

class RepoIngester:
    def __init__(self, config: Config = None, chroma_path: str = "./chroma_db"):
        self.config = config or Config()
        self.chroma_path = chroma_path
        self.memory_manager = MemoryManager(self.config.max_memory_usage)
        self.model = None
        self.client = None
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def _init_model(self):
        """Lazy initialization of the embedding model"""
        if self.model is None:
            self.logger.info(f"Loading embedding model: {self.config.embed_model}")
            self.model = SentenceTransformer(self.config.embed_model)
    
    def _init_chroma(self):
        """Initialize ChromaDB client"""
        if self.client is None:
            self.client = chromadb.PersistentClient(path=self.chroma_path)
    
    def clone_repo(self, repo_url: str, token: str = "", dest: str = "./tmp_repo") -> str:
        """Clone repository with proper error handling"""
        try:
            if os.path.exists(dest):
                shutil.rmtree(dest)
            
            os.makedirs(dest, exist_ok=True)
            
            if token and repo_url.startswith("https://"):
                url = repo_url.replace("https://", f"https://{token}@")
            else:
                url = repo_url
            
            self.logger.info(f"Cloning repository from {repo_url}")
            Repo.clone_from(url, dest, depth=1)  # Shallow clone for efficiency
            return dest
            
        except Exception as e:
            self.logger.error(f"Failed to clone repository: {e}")
            raise
    
    def should_process_file(self, file_path: Path) -> bool:
        try:
            # Check extension
            ext = file_path.suffix.lower()
            if ext not in self.config.supported_exts or ext in self.config.excluded_exts:
                return False
            
            if file_path.name in self.config.excluded_filenames:
                return False
            # Check file size
            size_mb = file_path.stat().st_size / (1024 * 1024)
            if size_mb > self.config.max_file_size_mb:
                self.logger.warning(f"Skipping large file: {file_path} ({size_mb:.2f}MB)")
                return False
            
            # Try to detect binary files
            try:
                with open(file_path, 'rb') as f:
                    chunk = f.read(1024)
                    if b'\x00' in chunk:  # Null bytes indicate binary
                        return False
            except:
                return False
                
            return True
            
        except Exception as e:
            self.logger.warning(f"Error checking file {file_path}: {e}")
            return False
    
    def discover_files(self, root_path: str) -> List[Path]:
        """Efficiently discover files to process"""
        files = []
        root = Path(root_path)
        
        # Common directories to skip
        skip_dirs = {'.git', '__pycache__', 'node_modules', '.venv', 'venv', 'build', 'dist', '.next', 'target'}
        
        for file_path in root.rglob("*"):
            # Skip if in excluded directory
            if any(part in skip_dirs for part in file_path.parts):
                continue
                
            if file_path.is_file() and self.should_process_file(file_path):
                files.append(file_path)
        
        self.logger.info(f"Found {len(files)} files to process")
        return files
    
    def read_file_safely(self, file_path: Path) -> Optional[str]:
        """Safely read file content with encoding detection"""
        encodings = ['utf-8', 'latin-1', 'ascii', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                    content = f.read()
                    # Basic sanity check for text content
                    if len(content.strip()) > 0:
                        return content
            except Exception as e:
                continue
        
        self.logger.warning(f"Could not read file: {file_path}")
        return None
    
    def chunk_text_improved(self, text: str) -> List[str]:
        """Improved text chunking with better overlap handling"""
        if len(text) <= self.config.chunk_size:
            return [text.strip()] if text.strip() else []
        
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = min(start + self.config.chunk_size, text_len)
            
            # Try to break at word boundaries
            if end < text_len:
                # Look for good break points (newlines, periods, spaces)
                for i in range(end, max(start + self.config.chunk_size // 2, end - 100), -1):
                    if text[i] in '\n.!?':
                        end = i + 1
                        break
                    elif text[i] == ' ':
                        end = i
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Calculate next start with overlap
            start = max(end - self.config.overlap, start + 1)
            if start >= end:  # Prevent infinite loops
                start = end
        
        return chunks
    
    def process_file_streaming(self, file_path: Path, root_path: Path) -> Generator[Tuple[str, Dict], None, None]:
        """Process file in streaming fashion to minimize memory usage"""
        try:
            content = self.read_file_safely(file_path)
            if not content:
                return
            
            chunks = self.chunk_text_improved(content)
            rel_path = file_path.relative_to(root_path)
            
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) < 10:  # Skip very small chunks
                    continue
                    
                metadata = {
                    "path": str(rel_path),
                    "chunk_index": i,
                    "extension": file_path.suffix,
                    "file_size": file_path.stat().st_size,
                    "chunk_length": len(chunk)
                }
                
                chunk_id = f"{rel_path}::{i}::{uuid.uuid4().hex[:8]}"
                yield chunk, metadata, chunk_id
                
        except Exception as e:
            self.logger.error(f"Error processing file {file_path}: {e}")
    
    def ingest_repository(self, repo_path: str, collection_name: str = None) -> int:
        """Main ingestion method with improved memory management"""
        self._init_model()
        self._init_chroma()
        
        if not collection_name:
            collection_name = Path(repo_path).name.replace('-', '_').replace('.', '_')
        
        collection = self.client.get_or_create_collection(name=collection_name)
        files = self.discover_files(repo_path)
        
        if not files:
            self.logger.warning("No files found to process")
            return 0
        
        total_chunks = 0
        batch_docs, batch_metadatas, batch_ids = [], [], []
        
        try:
            with tqdm(files, desc="Processing files") as pbar:
                for file_path in pbar:
                    pbar.set_description(f"Processing {file_path.name}")
                    
                    # Process file in streaming fashion
                    for chunk, metadata, chunk_id in self.process_file_streaming(file_path, Path(repo_path)):
                        batch_docs.append(chunk)
                        batch_metadatas.append(metadata)
                        batch_ids.append(chunk_id)
                        
                        # Process batch when full or memory pressure
                        if len(batch_docs) >= self.config.batch_size or self.memory_manager.should_cleanup():
                            chunks_processed = self._process_batch(collection, batch_docs, batch_metadatas, batch_ids)
                            total_chunks += chunks_processed
                            batch_docs, batch_metadatas, batch_ids = [], [], []
                            
                            # Force cleanup if memory usage is high
                            if self.memory_manager.should_cleanup():
                                self.memory_manager.force_cleanup()
                            
                            pbar.set_postfix({"chunks": total_chunks, "memory": f"{self.memory_manager.get_memory_usage():.1%}"})
            
            # Process remaining batch
            if batch_docs:
                chunks_processed = self._process_batch(collection, batch_docs, batch_metadatas, batch_ids)
                total_chunks += chunks_processed
            
            try:
                self.client.persist()
            except AttributeError:
                pass
            self.logger.info(f"Successfully ingested {total_chunks} chunks into collection '{collection_name}'")
            
        except Exception as e:
            self.logger.error(f"Error during ingestion: {e}")
            raise
        finally:
            # Cleanup
            self.model = None
            gc.collect()
        
        return total_chunks
    
    def _process_batch(self, collection, docs: List[str], metadatas: List[Dict], ids: List[str]) -> int:
        """Process a batch of documents"""
        if not docs:
            return 0
        
        try:
            embeddings = self.model.encode(docs, show_progress_bar=False, convert_to_numpy=True)
            collection.add(
                documents=docs,
                metadatas=metadatas,
                ids=ids,
                embeddings=embeddings
            )
            return len(docs)
        except Exception as e:
            self.logger.error(f"Error processing batch: {e}")
            return 0

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest repository into ChromaDB")
    parser.add_argument("repo_url", help="Repository URL to clone and ingest")
    parser.add_argument("--token", default="", help="GitHub token for private repos")
    parser.add_argument("--collection", help="Collection name (default: repo name)")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size for text splitting")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for processing")
    parser.add_argument("--max-file-size", type=float, default=5.0, help="Max file size in MB")
    parser.add_argument("--chroma-path", default="./chroma_db", help="ChromaDB storage path")
    
    args = parser.parse_args()
    
    # Create config
    config = Config(
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        max_file_size_mb=args.max_file_size
    )
    
    # Initialize ingester
    ingester = RepoIngester(config, args.chroma_path)
    
    try:
        # Clone repository
        tmp_dir = "./tmp_repo"
        repo_path = ingester.clone_repo(args.repo_url, args.token, tmp_dir)
        
        # Ingest repository
        total_chunks = ingester.ingest_repository(repo_path, args.collection)
        
        print(f"\n✅ Successfully ingested {total_chunks} chunks!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1
    finally:
        # Cleanup temporary directory
        if os.path.exists("./tmp_repo"):
            safe_delete("./tmp_repo")
    
    return 0





def safe_delete(path):
    if os.path.exists(path):
        try:
            shutil.rmtree(path)
        except PermissionError:
            # Fix Windows read-only files
            for root, dirs, files in os.walk(path):
                for dir in dirs:
                    os.chmod(os.path.join(root, dir), 0o777)
                for file in files:
                    os.chmod(os.path.join(root, file), 0o777)
            shutil.rmtree(path)


if __name__ == "__main__":
    exit(main())