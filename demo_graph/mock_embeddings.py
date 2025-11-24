"""Mock embeddings for demo purposes to avoid API calls."""

import hashlib
import numpy as np
from typing import List


class MockEmbeddings:
    """Mock embeddings that generate deterministic vectors without API calls.
    
    Uses hash-based generation to create consistent embeddings for the same text.
    """
    
    def __init__(self, embedding_dim: int = 1536):
        """Initialize mock embeddings.
        
        Args:
            embedding_dim: Dimension of embedding vectors (default matches text-embedding-3-small)
        """
        self.embedding_dim = embedding_dim
    
    def _generate_embedding(self, text: str) -> List[float]:
        """Generate a deterministic embedding vector for text.
        
        Args:
            text: Input text
            
        Returns:
            List of floats representing the embedding
        """
        # Use hash to generate deterministic but varied vectors
        hash_obj = hashlib.sha256(text.encode('utf-8'))
        hash_bytes = hash_obj.digest()
        
        # Generate embedding vector from hash
        embedding = []
        for i in range(self.embedding_dim):
            # Use different bytes from hash, cycling if needed
            byte_idx = i % len(hash_bytes)
            # Normalize to [-1, 1] range
            value = (hash_bytes[byte_idx] / 255.0) * 2 - 1
            embedding.append(value)
        
        # Normalize the vector to unit length for better cosine similarity behavior
        vec = np.array(embedding)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        
        return vec.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        return self._generate_embedding(text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        return [self._generate_embedding(text) for text in texts]

