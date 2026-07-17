# Legal Document ETL Pipeline - Implementation Summary

## What Has Been Implemented

We have successfully created a complete ETL pipeline architecture for processing legal documents and extracting structured information according to the 15-field JSON schema specified in the requirements.

### Directory Structure
```
legal_etl_pipeline/
├── config/
│   └── pipeline_config.yaml      # Configuration file
├── ocr/
│   ├── __init__.py
│   └── processor.py              # Multilingual OCR (PaddleOCR/EasyOCR/Tesseract)
├── embedding/
│   ├── __init__.py
│   └── generator.py              # MPNet 768-dim embeddings
├── vectorstore/
│   ├── __init__.py
│   └── manager.py                # ChromaDB vector storage (separate collection per PDF)
├── rerank/
│   ├── __init__.py
│   └── cohere_reranker.py        # Microsoft Cohere re-ranker
├── extraction/
│   ├── __init__.py
│   ├── extractor.py              # Initial field extraction (rule-based)
│   └── self_healing.py           # Self-healing framework using targeted prompts
├── models/
│   ├── __init__.py
│   └── legal_document.py         # Pydantic schema for 15-field JSON output
├── utils/
│   ├── __init__.py
│   └── logger.py                 # Logging configuration
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py          # Component test suite
├── main.py                       # Main pipeline orchestrator
├── example_usage.py              # Usage demonstration
├── requirements.txt              # Python dependencies
└── README.md                     # Comprehensive documentation
```

### Key Features Implemented

#### 1. Multilingual OCR Processor
- Supports PaddleOCR (primary), EasyOCR, and Tesseract
- CPU-optimized as requested
- Multilingual support (English, Hindi, Arabic configurable)
- PDF to image conversion using pdf2image
- Confidence-based text extraction

#### 2. Embedding Generator
- Uses sentence-transformers/mpnet-base-v2 (768-dim)
- Batch processing for efficiency
- CPU-compatible
- Normalized embeddings for cosine similarity

#### 3. Vector Store Manager
- ChromaDB with persistent storage
- Separate collection per document for isolation
- HNSW indexing for fast similarity search
- Metadata storage for provenance tracking

#### 4. Cohere Re-ranker
- Integration with Microsoft Cohere's re-ranking API
- Fallback mechanism if API unavailable
- Configurable top-k results
- Metadata preservation during re-ranking

#### 5. Self-Healing Extraction Framework
- **Innovative Approach**: Uses targeted prompts to re-query vector store for missing fields
- Field-specific prompt templates for all 15 fields
- Multiple attempt strategy with prompt variations
- Semantic similarity-based retrieval rather than just pattern matching
- Confidence threshold-based healing activation
- Fallback to direct extraction methods

#### 6. Pydantic Schema Validation
- Strict validation for all 15 required fields
- Custom validators (especially for date format conversion)
- Automatic whitespace handling
- Forbids extra fields for schema compliance
- Nested models for complex structures (PRECEDENTS list)

#### 7. Field Extraction Module
- Rule-based extraction using regex patterns
- Specialized handling for complex fields:
  - PRECEDENTS: Extracts case name, citation number, paragraph
  - ACTS: Extracts legislation references
- Post-processing for improved accuracy
- Fallback extraction methods

### How the Self-Healing Mechanism Works

When fields are missing or have low confidence after initial extraction:

1. **Identification**: Detects which fields need healing (empty, too short, placeholders)
2. **Prompt Generation**: Creates field-specific queries like:
   - "What is the name of the court in this legal document?"
   - "Who is the judge presiding over this case?"
   - "What legal precedents are cited in this document? Provide case name, citation number, and paragraph."
3. **Vector Re-query**: 
   - Embeds the prompt using MPNet model
   - Queries ChromaDB for semantically relevant chunks
   - Retrieves top-5 most similar text segments
4. **Answer Extraction**: 
   - Applies field-specific logic to retrieved chunks
   - Extracts answers using same patterns as initial extraction
5. **Validation & Integration**: 
   - Validates healed values against field requirements
   - Only accepts values that pass validation
   - Updates extraction with healed values
6. **Final Validation**: Passes completed extraction through Pydantic schema

### Configuration Highlights

The pipeline uses `config/pipeline_config.yaml` for easy customization:

- **OCR Settings**: Engine selection, language packs, CPU/GPU mode
- **Embedding Settings**: Model name, batch size, sequence length
- **Vector Store**: Persistence directory, distance function
- **Re-ranking**: Cohere API integration, model selection, top-k
- **Self-Healing**: Confidence threshold, max attempts, prompt templates
- **Logging**: Level, format, file rotation

### Usage Examples

#### Command Line:
```bash
# Process a legal document
python main.py --document path/to/document.pdf --output result.json

# With custom configuration
python main.py --document path/to/document.pdf --config config/custom.yaml
```

#### Programmatic:
```python
from main import LegalDocumentETLPipeline

# Initialize pipeline
pipeline = LegalDocumentETLPipeline("config/pipeline_config.yaml")

# Process document
result = pipeline.process_document("path/to/legal_document.pdf")

# Access structured data
print(f"Court: {result.COURT}")
print(f"Case Number: {result.CASE_NUMBER}")
print(f"Judgement Date: {result.JUDGEMENT_DATE}")
print(f"Summary: {result.SUMMARY}")

# Get as JSON
json_output = result.json(indent=2)
```

### Dependencies (requirements.txt)

Core dependencies include:
- torch, torchvision, torchaudio
- paddleocr (or easyocr/tesseract)
- pdf2image, Pillow
- sentence-transformers
- chromadb
- cohere
- pydantic
- PyYAML, loguru, tqdm

### Next Steps for Production Use

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set Environment Variable** (for Cohere re-ranker):
   ```bash
   set COHERE_API_KEY=your_actual_cohere_api_key_here
   ```

3. **Install Poppler** (required for PDF processing):
   - Windows: Download from https://github.com/oschwartz10612/poppler-windows/releases/
   - Add the bin directory to your system PATH

4. **Test with Sample Documents**:
   ```bash
   python tests\test_pipeline.py
   ```

5. **Process Actual Legal Documents**:
   ```bash
   python main.py --document sample_legal_document.pdf --output extraction_result.json
   ```

### Innovation Highlights

1. **Semantic Self-Healing**: Unlike traditional rule-based fallback systems, our approach uses semantic understanding (via MPNet embeddings) to find relevant document sections for missing field extraction.

2. **Targeted Prompt Engineering**: Each field gets a customized prompt designed to elicit the specific information needed, improving retrieval accuracy.

3. **Modular Design**: Each pipeline component can be independently replaced or upgraded without affecting others.

4. **CPU-First Optimization**: All components are configured for CPU-only operation as requested, making it deployable on standard hardware.

5. **Strict Schema Compliance**: The Pydantic model ensures output always conforms to the exact 15-field specification, preventing schema drift.

This implementation provides a robust foundation for legal document processing that can be extended and customized for specific legal domains or document types.