"""
BM25 Retriever Module
Provides keyword-based retrieval using BM25Okapi with multilingual tokenization (English + Hindi)
"""

import logging
import os
import re
import json
import unicodedata
from typing import List, Dict, Any, Optional

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Hindi Unicode ranges for Devanagari script
_DEVANAGARI_RANGE = re.compile(r'[\u0900-\u097F]')


def _is_hindi_text(text: str) -> bool:
    """Check if text contains Devanagari (Hindi) characters"""
    return bool(_DEVANAGARI_RANGE.search(text))


def _tokenize_hindi(text: str) -> List[str]:
    """
    Tokenize Hindi (Devanagari) text.
    
    Uses indic-nlp-library for proper word segmentation when available,
    falls back to regex-based splitting on whitespace + punctuation boundaries.
    The Indic NLP tokenizer handles:
      - Devanagari conjuncts and matras
      - Hindi punctuation (purna viram, etc.)
      - Mixed Hindi-English text
    """
    try:
        from indicnlp.tokenize import indic_tokenize
        tokens = list(indic_tokenize.trivial_tokenize(text, lang='hi'))
        # Lowercase and strip empty
        return [t.strip().lower() for t in tokens if t.strip()]
    except ImportError:
        logger.warning("indic-nlp-library not installed; falling back to regex Hindi tokenization")
    except Exception as e:
        logger.warning(f"Indic NLP tokenization failed, using fallback: {e}")
    
    # Fallback: split on whitespace and common Hindi/English punctuation
    # Preserves Devanagari characters, digits, and basic Latin
    tokens = re.split(r'[^\w\u0900-\u097F]+', text.lower())
    return [t for t in tokens if t.strip()]


def _tokenize_english(text: str) -> List[str]:
    """Tokenize English text with lowercasing and punctuation removal"""
    # Split on non-alphanumeric, keep words
    tokens = re.split(r'[^a-zA-Z0-9]+', text.lower())
    return [t for t in tokens if t and len(t) > 1]


def tokenize_multilingual(text: str) -> List[str]:
    """
    Tokenize text that may contain both English and Hindi.
    
    Strategy: split text into runs of Devanagari vs Latin characters,
    apply the appropriate tokenizer to each run, and concatenate.
    """
    if not text or not text.strip():
        return []
    
    # Normalize unicode (NFC for consistent Devanagari representation)
    text = unicodedata.normalize('NFC', text)
    
    # Split into segments: Devanagari runs vs everything else
    # This regex captures contiguous Devanagari blocks (including matras, nuktas, digits)
    segments = re.split(r'([\u0900-\u097F\u0966-\u096F]+(?:\s+[\u0900-\u097F\u0966-\u096F]+)*)', text)
    
    all_tokens = []
    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue
        if _is_hindi_text(segment):
            all_tokens.extend(_tokenize_hindi(segment))
        else:
            all_tokens.extend(_tokenize_english(segment))
    
    return all_tokens


class BM25Retriever:
    """
    BM25-based keyword retriever for document chunks.
    
    Builds an in-memory BM25Okapi index from text chunks and supports
    multilingual queries (English + Hindi). The index can be persisted
    to disk for reuse across pipeline runs.
    """
    
    def __init__(self, bm25_config: Optional[dict] = None):
        """
        Initialize BM25 retriever.
        
        Args:
            bm25_config: Configuration dict with keys:
                - k1 (float): Term frequency saturation, default 1.5
                - b (float): Document length normalization, default 0.75
                - persist_directory (str): Directory to save/load indices
        """
        config = bm25_config or {}
        self.k1 = config.get('k1', 1.5)
        self.b = config.get('b', 0.75)
        self.persist_directory = config.get('persist_directory', './bm25_index')
        
        # In-memory storage: document_id -> {bm25_index, chunks, tokenized_corpus, metadatas}
        self._indices: Dict[str, Dict[str, Any]] = {}
        
        logger.info(f"BM25 Retriever initialized (k1={self.k1}, b={self.b})")
    
    def build_index(self, document_id: str, chunks: List[str],
                    metadatas: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        Build a BM25 index for a document's chunks.
        
        Args:
            document_id: Unique ID for the document
            chunks: List of text chunks
            metadatas: Optional metadata for each chunk
        """
        if not chunks:
            logger.warning(f"No chunks provided for document {document_id}, skipping BM25 index")
            return
        
        logger.info(f"Building BM25 index for document {document_id} with {len(chunks)} chunks")
        
        # Tokenize all chunks using multilingual tokenizer
        tokenized_corpus = [tokenize_multilingual(chunk) for chunk in chunks]
        
        # Build BM25 index
        bm25_index = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        
        self._indices[document_id] = {
            'bm25': bm25_index,
            'chunks': chunks,
            'tokenized_corpus': tokenized_corpus,
            'metadatas': metadatas or [{}] * len(chunks)
        }
        
        logger.info(f"BM25 index built for document {document_id}")
        
        # Persist to disk
        self._save_index(document_id)
    
    def query(self, document_id: str, query_text: str,
              n_results: int = 5) -> Dict[str, Any]:
        """
        Query the BM25 index for a document.
        
        Args:
            document_id: ID of the document to query
            query_text: Query text (English, Hindi, or mixed)
            n_results: Number of top results to return
            
        Returns:
            Dictionary matching ChromaDB query result format:
            {
                'documents': [[chunk1, chunk2, ...]],
                'metadatas': [[meta1, meta2, ...]],
                'distances': [[score1, score2, ...]],  # BM25 scores (higher = more relevant)
                'ids': [[id1, id2, ...]]
            }
        """
        # Try to load index if not in memory
        if document_id not in self._indices:
            self._load_index(document_id)
        
        if document_id not in self._indices:
            logger.error(f"No BM25 index found for document {document_id}")
            return {'documents': [[]], 'metadatas': [[]], 'distances': [[]], 'ids': [[]]}
        
        index_data = self._indices[document_id]
        bm25 = index_data['bm25']
        chunks = index_data['chunks']
        metadatas = index_data['metadatas']
        
        # Tokenize query using the same multilingual tokenizer
        query_tokens = tokenize_multilingual(query_text)
        
        if not query_tokens:
            logger.warning(f"Query tokenized to empty for: '{query_text}'")
            return {'documents': [[]], 'metadatas': [[]], 'distances': [[]], 'ids': [[]]}
        
        # Get BM25 scores for all documents
        scores = bm25.get_scores(query_tokens)
        
        # Get top-n indices sorted by score (descending)
        n_results = min(n_results, len(chunks))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n_results]
        
        # Build result in ChromaDB-compatible format
        result_docs = [chunks[i] for i in top_indices]
        result_metas = [metadatas[i] for i in top_indices]
        result_scores = [float(scores[i]) for i in top_indices]
        result_ids = [f"{document_id}_chunk_{i}" for i in top_indices]
        
        return {
            'documents': [result_docs],
            'metadatas': [result_metas],
            'distances': [result_scores],
            'ids': [result_ids]
        }
    
    def delete_index(self, document_id: str) -> bool:
        """Remove a document's BM25 index from memory and disk"""
        if document_id in self._indices:
            del self._indices[document_id]
        
        index_path = self._get_index_path(document_id)
        if os.path.exists(index_path):
            os.remove(index_path)
            logger.info(f"Deleted BM25 index for document {document_id}")
            return True
        return False
    
    def _get_index_path(self, document_id: str) -> str:
        """Get the file path for a document's persisted BM25 index"""
        safe_id = "".join(c if c.isalnum() or c in ['-', '_'] else '_' for c in document_id)
        return os.path.join(self.persist_directory, f"bm25_{safe_id}.json")
    
    def _save_index(self, document_id: str) -> None:
        """Persist a BM25 index to disk as JSON (safe serialization)"""
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            index_path = self._get_index_path(document_id)
            
            # Save chunks, metadatas, tokenized_corpus as JSON
            # BM25Okapi object is rebuilt from tokenized corpus on load
            data_to_save = {
                'chunks': self._indices[document_id]['chunks'],
                'metadatas': self._indices[document_id]['metadatas'],
                'tokenized_corpus': self._indices[document_id]['tokenized_corpus'],
                'k1': self.k1,
                'b': self.b
            }
            
            with open(index_path, 'w', encoding='utf-8') as f:
                json.dump(data_to_save, f, ensure_ascii=False)
            
            logger.debug(f"BM25 index saved to {index_path}")
            
        except Exception as e:
            logger.error(f"Failed to save BM25 index for {document_id}: {e}")
    
    def _load_index(self, document_id: str) -> None:
        """Load a persisted BM25 index from disk (JSON format)"""
        index_path = self._get_index_path(document_id)
        
        if not os.path.exists(index_path):
            logger.debug(f"No persisted BM25 index found at {index_path}")
            return
        
        try:
            with open(index_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Rebuild BM25 index from tokenized corpus
            bm25_index = BM25Okapi(
                data['tokenized_corpus'],
                k1=data.get('k1', self.k1),
                b=data.get('b', self.b)
            )
            
            self._indices[document_id] = {
                'bm25': bm25_index,
                'chunks': data['chunks'],
                'tokenized_corpus': data['tokenized_corpus'],
                'metadatas': data['metadatas']
            }
            
            logger.info(f"BM25 index loaded from {index_path} ({len(data['chunks'])} chunks)")
            
        except Exception as e:
            logger.error(f"Failed to load BM25 index for {document_id}: {e}")
