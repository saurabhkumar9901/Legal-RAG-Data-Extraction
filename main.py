#!/usr/bin/env python3
"""
Main ETL Pipeline for Legal Document Processing
Orchestrates OCR, embedding, vector storage, re-ranking, and field extraction
"""

import os
import yaml
import logging
import os
import argparse
import sys
import re
import json
import uuid
import tempfile
import pypdfium2 as pdfium
from pathlib import Path
from typing import Dict, Any, Optional, List
from google import genai

# Import pipeline components
from ocr.processor import OCRProcessor
from embedding.generator import EmbeddingGenerator
from vectorstore.manager import VectorStoreManager
from extraction.rag_extractor import RagExtractor
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from utils.logger import setup_logger
from models.legal_document import LegalExtraction

# Setup logging
setup_logger()
logger = logging.getLogger(__name__)

# Load environment variables from .env file
def load_env_file(env_path: str = None):
    """Load environment variables from a .env file"""
    if env_path is None:
        # Default to .env file in the same directory as this script
        env_path = os.path.join(os.path.dirname(__file__), ".env")
    
    try:
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    key, value = line.split('=', 1)
                    os.environ[key] = value
        logger.info(f"Loaded environment variables from {env_path}")
    except FileNotFoundError:
        logger.warning(f".env file not found at {env_path}")
    except Exception as e:
        logger.warning(f"Failed to load .env file: {e}")

# Load .env file
load_env_file()

class LegalDocumentETLPipeline:
    """Main ETL pipeline for legal document processing"""
    
    def __init__(self, config_path: str = "config/pipeline_config.yaml"):
        """Initialize pipeline with configuration"""
        self.config = self._load_config(config_path)
        self._initialize_components()
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
    
    def _initialize_components(self):
        """Initialize all pipeline components"""
        logger.info("Initializing pipeline components...")
        
        use_modal = self.config.get('backend', {}).get('use_modal', False)
        
        # Initialize OCR processor
        ocr_config = self.config['ocr']
        ocr_config['use_modal'] = use_modal
        self.ocr_processor = OCRProcessor(ocr_config)
        
        # Initialize embedding generator
        embed_config = self.config['embedding']
        embed_config['use_modal'] = use_modal
        self.embedding_generator = EmbeddingGenerator(embed_config)
        
        # Initialize vector store manager
        self.vector_store_manager = VectorStoreManager(self.config['vectorstore'])
        
        # Initialize BM25 retriever
        retrieval_config = self.config.get('retrieval', {})
        bm25_config = retrieval_config.get('bm25', {})
        self.bm25_retriever = BM25Retriever(bm25_config)
        
        # Initialize hybrid retriever
        self.hybrid_retriever = HybridRetriever(
            vector_store_manager=self.vector_store_manager,
            embedding_generator=self.embedding_generator,
            bm25_retriever=self.bm25_retriever,
            retrieval_config=retrieval_config
        )
        
        # Initialize RAG extractor with hybrid retriever
        # Merge LLM config into extraction config so extractor has model info
        extract_config = self.config['extraction']
        extract_config['use_modal'] = use_modal
        llm_config = self.config.get('llm', {})
        extract_config['model_name'] = llm_config.get('model_name', 'Qwen/Qwen2.5-7B-Instruct')
        extract_config['temperature'] = llm_config.get('temperature', 0.2)
        extract_config['max_new_tokens'] = llm_config.get('max_new_tokens', 256)
        extract_config['max_input_length'] = llm_config.get('max_input_length', 2048)
        
        self.rag_extractor = RagExtractor(
            self.embedding_generator,
            self.vector_store_manager,
            extract_config,
            hybrid_retriever=self.hybrid_retriever
        )
        
        logger.info("All components initialized successfully")
    
    def process_document(self, document_path: str) -> LegalExtraction:
        """
        Process a legal document through the complete ETL pipeline
        
        Args:
            document_path: Path to the input document (PDF or image)
            
        Returns:
            LegalExtraction: Extracted and validated legal document data
        """
        logger.info(f"Processing document: {document_path}")
        
        try:
            import uuid
            document_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, document_path))
            
            # Check if document already exists in Vector Store
            existing_data = self.vector_store_manager.get_all_chunks(document_id)
            chunks = existing_data.get('chunks', [])
            
            # For fallback text extraction (regex parsing) we still need raw_text
            raw_text = ""
            
            if chunks:
                logger.info(f"Found {len(chunks)} existing chunks in ChromaDB for {document_path}. Skipping OCR and Embedding.")
                raw_text = "\n".join(chunks)
            else:
                # Step 1: Format detection and OCR processing
                logger.info("Step 1: OCR Processing")
                raw_text = self.ocr_processor.extract_text(document_path)
                
                # Step 2: Text preprocessing and chunking
                logger.info("Step 2: Text Preprocessing")
                chunks = self._preprocess_and_chunk(raw_text)
                
                # Step 3: Generate embeddings
                logger.info("Step 3: Embedding Generation")
                embeddings = self.embedding_generator.generate_embeddings(chunks)
                
                # Step 4: Store in vector database
                logger.info("Step 4: Vector Storage")
                document_id = self.vector_store_manager.store_document_chunks(
                    document_path, chunks, embeddings
                )
            
            # Step 4b: Build BM25 index from the chunks
            logger.info("Step 4b: BM25 Index Construction")
            chunk_metadatas = [
                {
                    "document_path": document_path,
                    "document_id": document_id,
                    "chunk_index": i,
                    "source": os.path.basename(document_path)
                }
                for i in range(len(chunks))
            ]
            self.bm25_retriever.build_index(document_id, chunks, chunk_metadatas)
            
            # Step 5: Visual PDF Slicing and Upload
            logger.info("Step 5: Visual PDF Slicing (First 3 and Last 3 pages)")
            import pypdfium2 as pdfium
            import tempfile
            from google import genai
            
            doc = pdfium.PdfDocument(document_path)
            num_pages = len(doc)
            pages_to_extract = set()
            for i in range(min(3, num_pages)):
                pages_to_extract.add(i)
            for i in range(max(0, num_pages - 3), num_pages):
                pages_to_extract.add(i)
            pages_list = sorted(list(pages_to_extract))
            
            new_doc = pdfium.PdfDocument.new()
            new_doc.import_pages(doc, pages_list)
            
            fd, temp_pdf_path = tempfile.mkstemp(suffix=".pdf")
            os.close(fd)
            new_doc.save(temp_pdf_path)
            
            logger.info("Uploading visual PDF slice to Gemini...")
            genai_client = genai.Client()
            uploaded_file = genai_client.files.upload(file=temp_pdf_path)
            
            # Step 6: Hybrid Visual + RAG Extraction
            logger.info("Step 6: Hybrid Visual-RAG Field Extraction")
            is_short_document = num_pages <= 3
            initial_extraction = self.rag_extractor.initial_extract(
                document_id, uploaded_file, is_short_document=is_short_document, num_pages=num_pages
            )
            
            # Cleanup local temp file
            os.remove(temp_pdf_path)
            try:
                genai_client.files.delete(name=uploaded_file.name)
            except Exception:
                pass
            
            # Step 5b: Global Regex Fallback for NEUTRAL_CITATION
            if not initial_extraction.get("NEUTRAL_CITATION"):
                logger.info("Attempting global fallback for NEUTRAL_CITATION...")
                import re
                nc_patterns = [
                    r"\d{4}\s*:\s*[A-Za-z0-9-]+\s*:\s*\d+(?:\s*-\s*[A-Za-z0-9]+)?",
                    r"\d{4}\s+INSC\s+\d+"
                ]
                
                found = False
                for pattern in nc_patterns:
                    match = re.search(pattern, raw_text, re.IGNORECASE)
                    if match:
                        initial_extraction["NEUTRAL_CITATION"] = match.group(0).strip()
                        logger.info(f"Global Regex fallback extracted NEUTRAL_CITATION: {match.group(0)}")
                        found = True
                        break
                        
                # If still not found, try reading raw PDF directly (docling might have stripped it as footer)
                if not found and str(document_path).lower().endswith('.pdf'):
                    try:
                        import pypdfium2 as pdfium
                        pdf_doc = pdfium.PdfDocument(document_path)
                        # Usually citations are on the first page
                        first_page_text = pdf_doc[0].get_textpage().get_text_range()
                        for pattern in nc_patterns:
                            match = re.search(pattern, first_page_text, re.IGNORECASE)
                            if match:
                                initial_extraction["NEUTRAL_CITATION"] = match.group(0).strip()
                                logger.info(f"pypdfium2 fallback extracted NEUTRAL_CITATION: {match.group(0)}")
                                found = True
                                break
                        pdf_doc.close()
                    except Exception as e:
                        logger.warning(f"pypdfium2 fallback failed: {e}")
            
            # Step 5c: Expand cites_paragraph to capture full paragraph block
            logger.info("Step 5c: Expanding cites_paragraph boundaries...")
            for precedent in (initial_extraction.get("PRECEDENTS") or []):
                if isinstance(precedent, dict):
                    snippet = precedent.get("cites_paragraph")
                    if snippet and len(snippet) > 20:
                        if "\n\n[...] " in snippet:
                            logger.info(f"Snippet already contains concatenated paragraphs for {precedent.get('case_name')}. Skipping expansion to avoid truncating.")
                            continue
                        
                        import re
                        # Create a highly robust regex to survive LLM punctuation/spacing cleanup
                        alphanum = [c for c in snippet if c.isalnum()]
                        if alphanum:
                            search_chars = alphanum[:60]
                            robust_pattern = r'[^a-zA-Z0-9]*'.join(re.escape(c) for c in search_chars)
                            match = re.search(robust_pattern, raw_text, re.IGNORECASE)
                            if match:
                                start_match = match.start()
                                
                                # Targeted LLM Semantic Expansion
                                # Use a massive context window around the snippet
                                # Go back 3000 characters and forward 9000 characters to prevent truncation
                                intervals = [(max(0, start_match - 3000), min(len(raw_text), start_match + 9000))]
                                
                                # Gather all other mentions to ensure we don't miss formal citations
                                search_terms = []
                                citation = precedent.get("citation")
                                if citation and len(citation) > 4:
                                    search_terms.append(citation)
                                    
                                case_name = precedent.get("case_name", "")
                                if case_name and len(case_name) > 5:
                                    main_name = re.split(r'\s+v\.?\s+|\s+vs\.?\s+', case_name, flags=re.IGNORECASE)[0].strip()
                                    if len(main_name) > 4:
                                        search_terms.append(main_name)
                                        
                                for term in search_terms:
                                    for m in re.finditer(re.escape(term), raw_text, re.IGNORECASE):
                                        m_start = max(0, m.start() - 1500)
                                        m_end = min(len(raw_text), m.start() + 1500)
                                        intervals.append((m_start, m_end))
                                
                                # Merge overlapping intervals to ensure chronological order
                                intervals.sort()
                                merged_intervals = []
                                for interval in intervals:
                                    if not merged_intervals:
                                        merged_intervals.append(interval)
                                    else:
                                        last_start, last_end = merged_intervals[-1]
                                        if interval[0] <= last_end:
                                            merged_intervals[-1] = (last_start, max(last_end, interval[1]))
                                        else:
                                            merged_intervals.append(interval)
                                
                                context_chunk = "\n\n[...]\n\n".join([raw_text[start:end] for start, end in merged_intervals])
                                
                                try:
                                    from langchain_google_genai import ChatGoogleGenerativeAI
                                    from langchain_core.prompts import PromptTemplate
                                    from langchain_core.output_parsers import StrOutputParser
                                    
                                    llm = ChatGoogleGenerativeAI(
                                        model=self.rag_extractor.model_name,
                                        temperature=0.0,
                                        max_retries=1
                                    )
                                    
                                    target_type = "citation"
                                    target_value = precedent.get("citation")
                                    if not target_value or len(target_value) < 4:
                                        target_type = "case"
                                        target_value = precedent.get("case_name", "the cited case")

                                    prompt = PromptTemplate.from_template(
                                        "You are an expert legal data extraction assistant.\n"
                                        f"We need to extract ALL paragraphs discussing the {target_type}: \"{{target_value}}\".\n"
                                        "Here is a snippet of one such paragraph: \"{snippet}\"\n\n"
                                        "Your task:\n"
                                        f"1. Find ALL paragraphs in the Text Chunk that discuss this {target_type} (e.g., the formal citation, the snippet, and any '(Supra)' references).\n"
                                        "2. Extract each complete paragraph from its true beginning.\n"
                                        "3. If there are block quotes from the precedent, extract ONLY the quoted text itself without introductory sentences.\n"
                                        "4. Concatenate ALL extracted paragraphs separated by '\\n\\n[...] '.\n"
                                        "5. Output the extracted text VERBATIM. DO NOT summarize or truncate.\n"
                                        "6. Fix missing spaces caused by OCR errors but do not alter actual words.\n\n"
                                        "Text Chunk:\n"
                                        "------------------------\n"
                                        "{context_chunk}\n"
                                        "------------------------\n\n"
                                        "Output ONLY the extracted, corrected text."
                                    )
                                    
                                    chain = prompt | llm | StrOutputParser()
                                    
                                    logger.info("Sleeping 5 seconds to respect Gemini Free Tier 15 RPM limits...")
                                    import time
                                    time.sleep(5)
                                    
                                    logger.info(f"Calling Gemini API for targeted expansion. (Note: It may seem stuck here if connection fails due to max retries 10)")
                                    healed_expanded = chain.invoke({
                                        "target_value": target_value,
                                        "snippet": snippet, 
                                        "context_chunk": context_chunk
                                    }).strip()
                                    
                                    if len(healed_expanded) >= len(snippet):
                                        precedent["cites_paragraph"] = healed_expanded
                                        logger.info(f"Targeted LLM expansion successful for {precedent.get('case_name', 'Unknown')}")
                                    else:
                                        logger.warning(f"Targeted LLM expansion returned shorter text for {precedent.get('case_name', 'Unknown')}. Keeping original.")
                                except Exception as e:
                                    logger.warning(f"Targeted LLM expansion failed: {e}")
            
            # Step 6: Initial Pydantic Validation to find missing or invalid fields
            logger.info("Step 6: Pydantic Validation")
            failed_fields = []
            
            # Identify which fields are missing or fail validation
            from pydantic import ValidationError
            try:
                LegalExtraction(**initial_extraction)
            except ValidationError as e:
                for error in e.errors():
                    field = error.get("loc", [""])[0]
                    if field not in failed_fields:
                        failed_fields.append(field)
            
            # Step 7: Self-Healing RAG for failed fields
            if failed_fields:
                logger.info(f"Step 7: Self-Healing {len(failed_fields)} failed fields")
                final_extraction = self.rag_extractor.heal_fields(initial_extraction, failed_fields, document_id)
            else:
                logger.info("Step 7: Skipping Self-Healing (All fields valid)")
                final_extraction = initial_extraction
            
            # Step 8: Final Validation and output
            logger.info("Step 8: Final Validation and Structuring")
            try:
                legal_doc = LegalExtraction(**final_extraction)
            except ValidationError as e:
                logger.warning("Final validation still had errors. Attempting to construct partial document.")
                # We can fallback to construct model without strict validation or just let it raise
                # For strict pipeline, we raise
                raise e
                
            logger.info(f"Successfully processed document: {document_path}")
            return legal_doc
            
        except Exception as e:
            logger.error(f"Failed to process document {document_path}: {e}")
            raise
    
    def _preprocess_and_chunk(self, text: str) -> List[str]:
        """
        Preprocess text and split into chunks for embedding.
        
        Uses recursive character splitting with configurable overlap to preserve
        legal document structure (section numbers, citations, paragraph boundaries).
        
        Args:
            text: Raw extracted text
            
        Returns:
            List of text chunks
        """
        # Clean text (preserve all Unicode — Hindi, legal symbols, etc.)
        cleaned_text = self._clean_text(text)
        
        # Read chunking config
        chunk_config = self.config.get('chunking', {})
        strategy = chunk_config.get('strategy', 'recursive')
        chunk_size = chunk_config.get('chunk_size', 1500)
        chunk_overlap = chunk_config.get('chunk_overlap', 200)
        separators = chunk_config.get('separators', ["\n\n", "\n", ". ", " "])
        
        if strategy == 'recursive':
            chunks = self._recursive_split(cleaned_text, separators, chunk_size, chunk_overlap)
        else:
            # Legacy sentence-based splitting (kept for backward compatibility)
            chunks = self._sentence_split(cleaned_text, chunk_size)
        
        logger.info(f"Created {len(chunks)} chunks (strategy={strategy}, size={chunk_size}, overlap={chunk_overlap})")
        return chunks if chunks else [cleaned_text]
    
    def _recursive_split(self, text: str, separators: List[str],
                         chunk_size: int, chunk_overlap: int) -> List[str]:
        """
        Recursively split text using a hierarchy of separators.
        
        Tries the first separator; if resulting pieces are still too large,
        recurse with the next separator. Adds overlap between adjacent chunks.
        
        Args:
            text: Text to split
            separators: Ordered list of separators (most preferred first)
            chunk_size: Maximum characters per chunk
            chunk_overlap: Characters to overlap between adjacent chunks
            
        Returns:
            List of text chunks with overlap
        """
        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []
        
        # Find the best separator for this level
        chosen_sep = None
        for sep in separators:
            if sep in text:
                chosen_sep = sep
                break
        
        if chosen_sep is None:
            # No separator works — hard split at chunk_size
            chunks = []
            for i in range(0, len(text), chunk_size - chunk_overlap):
                chunk = text[i:i + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            return chunks
        
        # Split on the chosen separator
        pieces = text.split(chosen_sep)
        
        # Merge small pieces back together up to chunk_size
        merged_chunks = []
        current_chunk = ""
        
        for piece in pieces:
            candidate = current_chunk + chosen_sep + piece if current_chunk else piece
            
            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    merged_chunks.append(current_chunk.strip())
                
                # If this single piece exceeds chunk_size, recurse with next separator
                if len(piece) > chunk_size:
                    remaining_seps = separators[separators.index(chosen_sep) + 1:]
                    if remaining_seps:
                        sub_chunks = self._recursive_split(piece, remaining_seps, chunk_size, chunk_overlap)
                        merged_chunks.extend(sub_chunks)
                        current_chunk = ""
                    else:
                        # Last resort: hard split
                        for i in range(0, len(piece), chunk_size - chunk_overlap):
                            chunk = piece[i:i + chunk_size].strip()
                            if chunk:
                                merged_chunks.append(chunk)
                        current_chunk = ""
                else:
                    current_chunk = piece
        
        if current_chunk and current_chunk.strip():
            merged_chunks.append(current_chunk.strip())
        
        # Add overlap between adjacent chunks
        if chunk_overlap > 0 and len(merged_chunks) > 1:
            overlapped_chunks = [merged_chunks[0]]
            for i in range(1, len(merged_chunks)):
                prev_chunk = merged_chunks[i - 1]
                # Prepend the tail of the previous chunk as overlap context
                overlap_text = prev_chunk[-chunk_overlap:] if len(prev_chunk) > chunk_overlap else prev_chunk
                overlapped_chunk = overlap_text + " " + merged_chunks[i]
                overlapped_chunks.append(overlapped_chunk.strip())
            return overlapped_chunks
        
        return merged_chunks
    
    def _sentence_split(self, text: str, max_chunk_length: int) -> List[str]:
        """Legacy sentence-based chunking (kept for backward compatibility)"""
        sentences = text.split('. ')
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < max_chunk_length:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """
        Clean text while preserving all meaningful characters.
        
        Only strips ASCII control characters (null, bell, etc.)
        and normalizes whitespace. Preserves all Unicode letters,
        digits, punctuation — including Hindi/Devanagari, legal
        symbols (§, ₹), citation brackets, and quotation marks.
        """
        # Strip ASCII control characters (keep \n, \r, \t for structure)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        # Normalize runs of whitespace (but preserve single newlines for structure)
        text = re.sub(r'[^\S\n]+', ' ', text)
        # Collapse 3+ newlines into 2 (preserve paragraph boundaries)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

def main():
    """Main entry point for the pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Legal Document ETL Pipeline')
    parser.add_argument('--document', '-d', required=True, help='Path to input document')
    parser.add_argument('--config', '-c', default='config/pipeline_config.yaml', 
                       help='Path to configuration file')
    parser.add_argument('--output', '-o', help='Output JSON file path')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = LegalDocumentETLPipeline(args.config)
    
    # Process document
    result = pipeline.process_document(args.document)
    
    # Output result
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result.model_dump(), f, indent=2, default=str)
        logger.info(f"Results saved to {args.output}")
    else:
        print(json.dumps(result.model_dump(), indent=2, default=str))

if __name__ == "__main__":
    main()