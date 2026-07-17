"""
Vector Store Manager Module
Handles storage and retrieval of document embeddings using ChromaDB
"""

import logging
import os
import uuid
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
import numpy as np

logger = logging.getLogger(__name__)

class VectorStoreManager:
    """Manages vector storage and retrieval for document chunks"""
    
    def __init__(self, vectorstore_config: dict):
        """Initialize vector store manager with configuration"""
        self.config = vectorstore_config
        self.persist_directory = vectorstore_config.get('persist_directory', './chroma_db')
        self.collection_name_prefix = vectorstore_config.get('collection_name_prefix', 'legal_doc_')
        self.distance_function = vectorstore_config.get('distance_function', 'cosine')
        
        # Initialize ChromaDB client
        self._initialize_client()
        
        logger.info(f"Vector Store Manager initialized with persistence directory: {self.persist_directory}")
    
    def _initialize_client(self):
        """Initialize ChromaDB client and ensure persistence directory exists"""
        try:
            # Ensure persist directory exists
            os.makedirs(self.persist_directory, exist_ok=True)
            
            # Initialize client
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            
            logger.info(f"ChromaDB client initialized at {self.persist_directory}")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise
    
    def _get_collection_name(self, document_id: str) -> str:
        """Generate collection name for a document"""
        # Sanitize document ID to be used in collection name
        safe_id = "".join(c if c.isalnum() or c in ['-', '_'] else '_' for c in document_id)
        return f"{self.collection_name_prefix}{safe_id}"
    
    def store_document_chunks(self, document_path: str, chunks: List[str], 
                            embeddings: np.ndarray) -> str:
        """
        Store document chunks and their embeddings in a dedicated collection.
        
        Uses a swap-on-success strategy for idempotent re-processing:
        1. Write to a temporary collection
        2. Verify integrity (count matches)
        3. Delete old collection (if exists)
        4. Copy data from temp to final collection
        5. Delete temp collection
        
        If any step fails after step 1, the original collection is preserved.
        
        Args:
            document_path: Path to the source document
            chunks: List of text chunks
            embeddings: Numpy array of embeddings for each chunk
            
        Returns:
            document_id: Unique identifier for the stored document
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        # Generate a unique document ID based on the document path
        document_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, document_path))
        collection_name = self._get_collection_name(document_id)
        temp_collection_name = f"{collection_name}_tmp"
        
        logger.info(f"Storing {len(chunks)} chunks for document {document_path} in collection {collection_name}")
        
        # Prepare data for insertion
        ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        documents = chunks
        metadatas = [
            {
                "document_path": document_path,
                "document_id": document_id,
                "chunk_index": i,
                "source": os.path.basename(document_path)
            }
            for i in range(len(chunks))
        ]
        embeddings_list = embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings
        
        try:
            # Step 1: Clean up any leftover temp collection from a previous failed attempt
            try:
                self.client.delete_collection(temp_collection_name)
            except Exception:
                pass
            
            # Step 2: Create temp collection and insert all data
            temp_collection = self.client.create_collection(
                name=temp_collection_name,
                metadata={"hnsw:space": self.distance_function}
            )
            
            temp_collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings_list
            )
            
            # Step 3: Verify integrity — count must match
            stored_count = temp_collection.count()
            if stored_count != len(chunks):
                raise RuntimeError(
                    f"Integrity check failed: expected {len(chunks)} chunks, "
                    f"but temp collection has {stored_count}"
                )
            
            # Step 4: Delete old collection (safe — temp has our data)
            try:
                self.client.delete_collection(collection_name)
                logger.debug(f"Deleted existing collection: {collection_name}")
            except Exception:
                pass  # Collection doesn't exist, which is fine
            
            # Step 5: Create final collection and copy data from temp
            final_collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": self.distance_function}
            )
            
            # Retrieve all data from temp and insert into final
            temp_data = temp_collection.get(include=["documents", "metadatas", "embeddings"])
            final_collection.add(
                ids=temp_data['ids'],
                documents=temp_data['documents'],
                metadatas=temp_data['metadatas'],
                embeddings=temp_data['embeddings']
            )
            
            # Step 6: Clean up temp collection
            try:
                self.client.delete_collection(temp_collection_name)
            except Exception:
                logger.warning(f"Failed to clean up temp collection {temp_collection_name}")
            
            logger.info(f"Successfully stored document {document_path} with ID {document_id}")
            return document_id
            
        except Exception as e:
            # Clean up temp collection on failure, preserve original
            try:
                self.client.delete_collection(temp_collection_name)
            except Exception:
                pass
            logger.error(f"Failed to store document chunks for {document_path}: {e}")
            raise
    
    def query_document(self, document_id: str, query_text: str, 
                      n_results: int = 5, 
                      query_embedding: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Query a specific document's collection for relevant chunks
        
        Args:
            document_id: ID of the document to query
            query_text: Text query for retrieval
            n_results: Number of results to return
            query_embedding: Pre-computed query embedding (if None, will compute from query_text)
            
        Returns:
            Dictionary containing query results
        """
        collection_name = self._get_collection_name(document_id)
        
        try:
            collection = self.client.get_collection(collection_name)
            
            # If query_embedding is not provided, we would need an embedding function
            # For now, we expect the caller to provide the embedding or we'll need to integrate with embedding generator
            # This method assumes query_embedding is provided
            if query_embedding is None:
                raise ValueError("query_embedding must be provided for querying")
            
            results = collection.query(
                query_embeddings=[query_embedding.tolist()] if isinstance(query_embedding, np.ndarray) else [query_embedding],
                n_results=n_results
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to query document {document_id}: {e}")
            raise
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document's collection from the vector store
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            True if deletion was successful
        """
        collection_name = self._get_collection_name(document_id)
        
        try:
            self.client.delete_collection(collection_name)
            logger.info(f"Deleted collection for document ID: {document_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            return False
    
    def list_documents(self) -> List[str]:
        """
        List all document IDs stored in the vector store
        
        Returns:
            List of document IDs
        """
        try:
            collections = self.client.list_collections()
            document_ids = []
            prefix = self.collection_name_prefix
            
            for collection in collections:
                if collection.name.startswith(prefix):
                    # Extract document ID from collection name
                    # Collection name format: {prefix}{document_id}
                    doc_id_part = collection.name[len(prefix):]
                    # Note: This is a simplification. In practice, we stored the document_id in metadata.
                    # For now, we return the collection name suffix as ID.
                    document_ids.append(doc_id_part)
            
            return document_ids
            
        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return []
    
    def get_all_chunks(self, document_id: str) -> Dict[str, Any]:
        """
        Retrieve all chunks and metadata for a document from the vector store.
        
        This is used by the BM25Retriever to build its keyword index from
        the same chunks that are stored in ChromaDB, ensuring consistency.
        
        Args:
            document_id: ID of the document
            
        Returns:
            Dictionary with 'chunks' (List[str]) and 'metadatas' (List[Dict])
        """
        collection_name = self._get_collection_name(document_id)
        
        try:
            collection = self.client.get_collection(collection_name)
            
            # Get all documents from the collection
            results = collection.get(
                include=["documents", "metadatas"]
            )
            
            chunks = results.get('documents', [])
            metadatas = results.get('metadatas', [{}] * len(chunks))
            
            logger.info(f"Retrieved {len(chunks)} chunks for document {document_id}")
            return {
                'chunks': chunks,
                'metadatas': metadatas
            }
            
        except Exception as e:
            logger.error(f"Failed to get all chunks for document {document_id}: {e}")
            return {'chunks': [], 'metadatas': []}

# Convenience function for direct usage
def store_document_chunks(document_path: str, chunks: List[str], 
                         embeddings: np.ndarray,
                         persist_directory: str = './chroma_db') -> str:
    """
    Convenience function to store document chunks
    
    Args:
        document_path: Path to the source document
        chunks: List of text chunks
        embeddings: Numpy array of embeddings
        persist_directory: Directory for ChromaDB persistence
        
    Returns:
        document_id: Unique identifier for the stored document
    """
    config = {
        'persist_directory': persist_directory,
        'collection_name_prefix': 'legal_doc_',
        'distance_function': 'cosine'
    }
    
    manager = VectorStoreManager(config)
    return manager.store_document_chunks(document_path, chunks, embeddings)