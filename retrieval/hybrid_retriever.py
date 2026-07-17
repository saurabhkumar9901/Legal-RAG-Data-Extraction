"""
Hybrid Retriever Module
Combines vector-based (ChromaDB) and keyword-based (BM25) retrieval
using Reciprocal Rank Fusion (RRF)
"""

import logging
import concurrent.futures
from typing import Dict, Any, Optional, List
import numpy as np

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retriever that fuses vector search and BM25 keyword search results.
    
    Uses Reciprocal Rank Fusion (RRF) to combine rankings from both systems.
    RRF score: score(d) = Σ weight / (k + rank(d))
    
    This is particularly effective for legal documents where:
    - Vector search captures semantic meaning (e.g., "court that heard the case")
    - BM25 captures exact keywords (e.g., "Section 302 IPC", "धारा 302")
    """
    
    def __init__(self, vector_store_manager, embedding_generator,
                 bm25_retriever, retrieval_config: Optional[dict] = None):
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store_manager: VectorStoreManager instance for embedding-based search
            embedding_generator: EmbeddingGenerator instance for query embedding
            bm25_retriever: BM25Retriever instance for keyword search
            retrieval_config: Configuration dict with keys:
                - strategy (str): "hybrid", "vector_only", or "bm25_only"
                - fusion.method (str): "rrf" (only RRF supported currently)
                - fusion.rrf_k (int): RRF constant, default 60
                - fusion.vector_weight (float): Weight for vector results, default 0.5
                - fusion.bm25_weight (float): Weight for BM25 results, default 0.5
                - fusion.top_k (int): Number of final results, default 10
        """
        self.vector_store_manager = vector_store_manager
        self.embedding_generator = embedding_generator
        self.bm25_retriever = bm25_retriever
        
        config = retrieval_config or {}
        self.strategy = config.get('strategy', 'hybrid')
        
        fusion_config = config.get('fusion', {})
        self.rrf_k = fusion_config.get('rrf_k', 60)
        self.vector_weight = fusion_config.get('vector_weight', 0.5)
        self.bm25_weight = fusion_config.get('bm25_weight', 0.5)
        self.top_k = fusion_config.get('top_k', 10)
        
        logger.info(
            f"HybridRetriever initialized: strategy={self.strategy}, "
            f"vector_weight={self.vector_weight}, bm25_weight={self.bm25_weight}, "
            f"rrf_k={self.rrf_k}, top_k={self.top_k}"
        )
    
    def query(self, document_id: str, query_text: str,
              n_results: int = 5,
              query_embedding: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Query using the configured retrieval strategy.
        
        Args:
            document_id: ID of the document to query
            query_text: Query text (supports English, Hindi, or mixed)
            n_results: Number of results to return
            query_embedding: Pre-computed query embedding (computed if None)
            
        Returns:
            Dictionary with keys: documents, metadatas, distances, ids
            (same format as ChromaDB query results)
        """
        n_results = n_results or self.top_k
        
        if self.strategy == 'vector_only':
            return self._vector_query(document_id, query_text, n_results, query_embedding)
        elif self.strategy == 'bm25_only':
            return self._bm25_query(document_id, query_text, n_results)
        else:  # hybrid
            return self._hybrid_query(document_id, query_text, n_results, query_embedding)
    
    def _vector_query(self, document_id: str, query_text: str,
                      n_results: int,
                      query_embedding: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Pure vector search"""
        if query_embedding is None:
            query_embedding = self.embedding_generator.generate_embedding(query_text)
        
        return self.vector_store_manager.query_document(
            document_id=document_id,
            query_text=query_text,
            n_results=n_results,
            query_embedding=query_embedding
        )
    
    def _bm25_query(self, document_id: str, query_text: str,
                    n_results: int) -> Dict[str, Any]:
        """Pure BM25 keyword search"""
        return self.bm25_retriever.query(
            document_id=document_id,
            query_text=query_text,
            n_results=n_results
        )
    
    def _hybrid_query(self, document_id: str, query_text: str,
                      n_results: int,
                      query_embedding: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Hybrid retrieval: run vector + BM25 in parallel, fuse with RRF.
        
        We fetch more candidates from each system (2x n_results) to ensure
        good coverage before fusion trims to the final top_k.
        """
        fetch_k = n_results * 2  # Over-fetch for better fusion
        
        if query_embedding is None:
            query_embedding = self.embedding_generator.generate_embedding(query_text)
        
        # Run both retrievals in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            vector_future = executor.submit(
                self._vector_query, document_id, query_text, fetch_k, query_embedding
            )
            bm25_future = executor.submit(
                self._bm25_query, document_id, query_text, fetch_k
            )
            
            vector_results = vector_future.result()
            bm25_results = bm25_future.result()
        
        # Fuse results using RRF
        fused = self._reciprocal_rank_fusion(vector_results, bm25_results, n_results)
        
        logger.debug(
            f"Hybrid query for '{query_text[:50]}...': "
            f"vector={len(vector_results.get('documents', [[]])[0])}, "
            f"bm25={len(bm25_results.get('documents', [[]])[0])}, "
            f"fused={len(fused.get('documents', [[]])[0])}"
        )
        
        return fused
    
    def _reciprocal_rank_fusion(self, vector_results: Dict[str, Any],
                                 bm25_results: Dict[str, Any],
                                 n_results: int) -> Dict[str, Any]:
        """
        Fuse two result sets using Reciprocal Rank Fusion (RRF).
        
        RRF score for document d:
            score(d) = vector_weight / (k + rank_vector(d)) + bm25_weight / (k + rank_bm25(d))
        
        where k is the RRF constant (default 60) that controls how much lower-ranked
        results are penalized.
        """
        # Build a unified chunk map: chunk_id -> {document, metadata, vector_rank, bm25_rank}
        chunk_map: Dict[str, Dict[str, Any]] = {}
        
        # Process vector results
        vector_docs = vector_results.get('documents', [[]])[0]
        vector_metas = vector_results.get('metadatas', [[]])[0]
        vector_ids = vector_results.get('ids', [[]])[0]
        
        for rank, (doc, meta, cid) in enumerate(zip(vector_docs, vector_metas, vector_ids)):
            chunk_map[cid] = {
                'document': doc,
                'metadata': meta or {},
                'vector_rank': rank,
                'bm25_rank': None
            }
        
        # Process BM25 results
        bm25_docs = bm25_results.get('documents', [[]])[0]
        bm25_metas = bm25_results.get('metadatas', [[]])[0]
        bm25_ids = bm25_results.get('ids', [[]])[0]
        bm25_scores = bm25_results.get('distances', [[]])[0]
        
        for rank, (doc, meta, cid) in enumerate(zip(bm25_docs, bm25_metas, bm25_ids)):
            if cid in chunk_map:
                chunk_map[cid]['bm25_rank'] = rank
            else:
                chunk_map[cid] = {
                    'document': doc,
                    'metadata': meta or {},
                    'vector_rank': None,
                    'bm25_rank': rank
                }
        
        # Calculate RRF scores
        scored_chunks: List[tuple] = []
        k = self.rrf_k
        
        for cid, data in chunk_map.items():
            rrf_score = 0.0
            
            if data['vector_rank'] is not None:
                rrf_score += self.vector_weight / (k + data['vector_rank'])
            
            if data['bm25_rank'] is not None:
                rrf_score += self.bm25_weight / (k + data['bm25_rank'])
            
            scored_chunks.append((cid, data, rrf_score))
        
        # Sort by RRF score descending, take top n_results
        scored_chunks.sort(key=lambda x: x[2], reverse=True)
        top_chunks = scored_chunks[:n_results]
        
        # Build output in ChromaDB-compatible format
        result_docs = [item[1]['document'] for item in top_chunks]
        result_metas = [item[1]['metadata'] for item in top_chunks]
        result_scores = [item[2] for item in top_chunks]
        result_ids = [item[0] for item in top_chunks]
        
        return {
            'documents': [result_docs],
            'metadatas': [result_metas],
            'distances': [result_scores],
            'ids': [result_ids]
        }
