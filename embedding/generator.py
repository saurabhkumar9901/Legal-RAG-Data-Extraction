"""
Embedding Generator Module
Handles text embedding generation using sentence-transformers models locally
"""

import logging
import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer
import torch

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Generates embeddings for text chunks using sentence-transformers locally"""
    
    def __init__(self, embedding_config: dict):
        """Initialize embedding generator with configuration"""
        self.config = embedding_config
        self.model_name = embedding_config.get('model_name', 'sentence-transformers/all-MiniLM-L6-v2')
        self.max_seq_length = embedding_config.get('max_seq_length', 512)
        self.batch_size = embedding_config.get('batch_size', 32)
        self.normalize_embeddings = embedding_config.get('normalize_embeddings', True)
        
        self.model = None
        self._initialize_model()
        
        logger.info(f"Embedding Generator initialized with model: {self.model_name}")
    
    def _initialize_model(self):
        """Initialize the sentence-transformers model"""
        try:
            self.model = SentenceTransformer(self.model_name)
            
            if self.max_seq_length:
                self.model.max_seq_length = self.max_seq_length
            
            # Use CPU unless config explicitly enables GPU
            use_gpu = self.config.get('use_gpu', False)
            self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
            self.model.to(self.device)
            
            logger.info(f"Model loaded natively on device: {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to initialize embedding model {self.model_name}: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of text chunks locally
        """
        if not texts:
            return np.array([]).reshape(0, -1)
        
        logger.info(f"Generating local embeddings for {len(texts)} text chunks...")
        
        if self.model is None:
            self._initialize_model()

        try:
            # Generate embeddings locally in batches
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings
            )
            
            logger.info(f"Generated local embeddings with shape: {embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text string
        """
        embeddings = self.generate_embeddings([text])
        return embeddings[0] if len(embeddings) > 0 else np.array([])
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings produced by this model"""
        return self.model.get_sentence_embedding_dimension()

# Convenience function for direct usage
def generate_embeddings(texts: List[str], 
                       model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                       batch_size: int = 32,
                       normalize: bool = True) -> np.ndarray:
    """
    Convenience function to generate embeddings for texts
    """
    config = {
        'model_name': model_name,
        'batch_size': batch_size,
        'normalize_embeddings': normalize
    }
    
    generator = EmbeddingGenerator(config)
    return generator.generate_embeddings(texts)