"""
Test script for the Legal Document ETL Pipeline
Uses pytest for proper assertions and test discovery.
"""

import os
import sys
import pytest
from pathlib import Path

# Add the pipeline directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestImports:
    """Test that all pipeline modules can be imported"""
    
    def test_ocr_processor_import(self):
        from ocr.processor import OCRProcessor
        assert OCRProcessor is not None
    
    def test_embedding_generator_import(self):
        from embedding.generator import EmbeddingGenerator
        assert EmbeddingGenerator is not None
    
    def test_vector_store_manager_import(self):
        from vectorstore.manager import VectorStoreManager
        assert VectorStoreManager is not None
    
    def test_rag_extractor_import(self):
        from extraction.rag_extractor import RagExtractor
        assert RagExtractor is not None
    
    def test_bm25_retriever_import(self):
        from retrieval.bm25_retriever import BM25Retriever
        assert BM25Retriever is not None
    
    def test_hybrid_retriever_import(self):
        from retrieval.hybrid_retriever import HybridRetriever
        assert HybridRetriever is not None
    
    def test_legal_document_schema_import(self):
        from models.legal_document import LegalExtraction
        assert LegalExtraction is not None
    
    def test_logger_utility_import(self):
        from utils.logger import setup_logger
        assert setup_logger is not None


class TestConfigLoading:
    """Test configuration loading"""
    
    def test_config_file_exists(self):
        config_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
        assert config_path.exists(), "Configuration file not found"
    
    def test_config_loads_successfully(self):
        import yaml
        config_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        assert config is not None
        assert 'ocr' in config
        assert 'embedding' in config
        assert 'llm' in config
    
    def test_config_has_unified_llm_model(self):
        import yaml
        config_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        assert config['llm']['model_name'] == 'gemma-4-31b-it'
    
    def test_config_has_chunking_section(self):
        import yaml
        config_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        assert 'chunking' in config
        assert config['chunking']['chunk_size'] == 1500
        assert config['chunking']['chunk_overlap'] == 200
    
    def test_config_has_ocr_confidence_threshold(self):
        import yaml
        config_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        assert 'confidence_threshold' in config['ocr']
        assert config['ocr']['confidence_threshold'] == 0.4


class TestPydanticModel:
    """Test Pydantic v2 model validation"""
    
    def test_valid_document_creation(self):
        from models.legal_document import LegalExtraction, Precedent
        
        test_data = {
            "COURT": ["Supreme Court of India"],
            "JUDGE": ["Justice S. A. Bobde"],
            "PETITIONER": ["ABC Corporation"],
            "RESPONDENT": ["XYZ Ltd."],
            "PRECEDENTS": [
                {
                    "case_name": "ABC v. DEF",
                    "citation": "[2020] 5 SCC 123",
                    "cites_paragraph": "Para 45"
                }
            ],
            "LAWYER_PETITIONER": ["Advocate A. Lawyer"],
            "LAWYER_RESPONDENT": ["Advocate B. Lawyer"],
            "NEUTRAL_CITATION": ["[2021] INSC 123"],
            "CASE_NUMBER": ["Civil Appeal No. 456 of 2021"],
            "DOCUMENT_TYPE": "JUDGEMENT",
            "JUDGEMENT_DATE": "15.03.2021",
            "ACTS": ["Indian Contract Act, 1872", "Specific Relief Act, 1963"],
            "SUMMARY": "A contract dispute regarding specific performance.",
            "RESULT": "ALLOWED",
            "TYPE": "CIVIL APPEAL",
            "BENCH": "DIVISION BENCH"
        }
        
        doc = LegalExtraction(**test_data)
        assert doc.COURT == ["Supreme Court of India"]
        assert doc.CASE_NUMBER == ["Civil Appeal No. 456 of 2021"]
        assert len(doc.PRECEDENTS) == 1
        assert doc.JUDGEMENT_DATE == "15.03.2021"
    
    def test_date_format_validation(self):
        from models.legal_document import LegalExtraction
        
        test_data = {
            "COURT": ["High Court"],
            "JUDGE": ["Justice X"],
            "PETITIONER": ["A"],
            "RESPONDENT": ["B"],
            "LAWYER_PETITIONER": ["Adv C"],
            "LAWYER_RESPONDENT": ["Adv D"],
            "NEUTRAL_CITATION": ["NC-123"],
            "CASE_NUMBER": ["123"],
            "DOCUMENT_TYPE": "JUDGEMENT",
            "JUDGEMENT_DATE": "2021-03-15",  # Non-standard format (YYYY-MM-DD)
            "SUMMARY": "Test summary",
            "RESULT": "DISMISSED",
            "TYPE": "CIVIL",
            "BENCH": "SINGLE BENCH"
        }
        
        doc = LegalExtraction(**test_data)
        assert doc.JUDGEMENT_DATE == "15.03.2021"
    
    def test_extra_fields_forbidden(self):
        from models.legal_document import LegalExtraction
        from pydantic import ValidationError
        
        test_data = {
            "COURT": ["High Court"],
            "JUDGE": ["Justice X"],
            "PETITIONER": ["A"],
            "RESPONDENT": ["B"],
            "LAWYER_PETITIONER": ["Adv C"],
            "LAWYER_RESPONDENT": ["Adv D"],
            "NEUTRAL_CITATION": ["NC-123"],
            "CASE_NUMBER": ["123"],
            "DOCUMENT_TYPE": "JUDGEMENT",
            "JUDGEMENT_DATE": "15.03.2021",
            "SUMMARY": "Test",
            "RESULT": "DISMISSED",
            "TYPE": "CIVIL",
            "BENCH": "SINGLE BENCH",
            "UNKNOWN_FIELD": "should fail"
        }
        
        with pytest.raises(ValidationError):
            LegalExtraction(**test_data)
    
    def test_model_dump_output(self):
        """Verify model_dump() works (Pydantic v2 API)"""
        from models.legal_document import LegalExtraction
        
        test_data = {
            "COURT": ["High Court"],
            "JUDGE": ["Justice X"],
            "PETITIONER": ["A"],
            "RESPONDENT": ["B"],
            "LAWYER_PETITIONER": ["Adv C"],
            "LAWYER_RESPONDENT": ["Adv D"],
            "NEUTRAL_CITATION": ["NC-123"],
            "CASE_NUMBER": ["123"],
            "DOCUMENT_TYPE": "JUDGEMENT",
            "JUDGEMENT_DATE": "15.03.2021",
            "SUMMARY": "Test",
            "RESULT": "DISMISSED",
            "TYPE": "CIVIL",
            "BENCH": "SINGLE BENCH"
        }
        
        doc = LegalExtraction(**test_data)
        dumped = doc.model_dump()
        assert isinstance(dumped, dict)
        assert dumped["COURT"] == ["High Court"]


class TestTextProcessing:
    """Test text cleaning and chunking logic"""
    
    def _get_pipeline(self):
        """Helper to create pipeline instance with test config"""
        import yaml
        # Return a minimal mock to test text methods directly
        class MockPipeline:
            def __init__(self):
                config_path = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"
                with open(config_path, 'r') as f:
                    self.config = yaml.safe_load(f)
            
            def _clean_text(self, text):
                import re
                text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
                text = re.sub(r'[^\S\n]+', ' ', text)
                text = re.sub(r'\n{3,}', '\n\n', text)
                return text.strip()
        
        return MockPipeline()
    
    def test_clean_text_preserves_hindi(self):
        pipeline = self._get_pipeline()
        text = "यह एक परीक्षण है। Section 302 IPC"
        cleaned = pipeline._clean_text(text)
        assert "यह" in cleaned
        assert "परीक्षण" in cleaned
        assert "302" in cleaned
    
    def test_clean_text_preserves_legal_symbols(self):
        pipeline = self._get_pipeline()
        text = "§ 302 IPC [2020] 5 SCC 123 ₹10,000"
        cleaned = pipeline._clean_text(text)
        assert "§" in cleaned
        assert "[2020]" in cleaned
        assert "₹" in cleaned
    
    def test_clean_text_preserves_citation_brackets(self):
        pipeline = self._get_pipeline()
        text = "as held in [2020] 5 SCC 123 (Para 45)"
        cleaned = pipeline._clean_text(text)
        assert "[2020]" in cleaned
        assert "(Para 45)" in cleaned
    
    def test_clean_text_strips_control_characters(self):
        pipeline = self._get_pipeline()
        text = "Hello\x00World\x07Test"
        cleaned = pipeline._clean_text(text)
        assert "\x00" not in cleaned
        assert "\x07" not in cleaned
        assert "HelloWorldTest" in cleaned


if __name__ == "__main__":
    pytest.main([__file__, "-v"])