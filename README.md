# Legal Document ETL Pipeline

A comprehensive ETL pipeline for extracting structured information from legal documents using OCR, embeddings, vector storage, re-ranking, and self-healing field extraction.

## Overview

This pipeline processes legal documents (PDFs, images) to extract key legal information into a structured JSON format matching a strict 15-field schema. The pipeline includes:

1. **Multilingual OCR** - Extracts text from scanned documents using PaddleOCR (CPU-optimized)
2. **Embedding Generation** - Uses MPNet (768-dim) model for semantic text understanding
3. **Vector Storage** - ChromaDB with separate collections per document for efficient retrieval
4. **Microsoft Cohere Re-ranker** - Improves retrieval relevance for field extraction
5. **Pydantic Schema Validation** - Ensures strict adherence to the required JSON structure
6. **Self-Healing Framework** - Recovers missing fields using targeted prompts and vector store re-querying
7. **Field Extraction** - Rule-based extraction with fallback to self-healing for missing data

## Target JSON Schema

The pipeline outputs JSON matching this exact structure:

```json
{
  "COURT": "string",
  "JUDGE": "string", 
  "PETITIONER": "string",
  "RESPONDENT": "string",
  "PRECEDENTS": [
    {"Case Name": "string", "Citation Number": "string", "Citation Paragraph": "string"}
  ],
  "LAWYER_PETITIONER": "string",
  "LAWYER_RESPONDENT": "string",
  "NEUTRAL_CITATION": "string",
  "CASE_NUMBER": "string",
  "JUDGEMENT_DATE": "string (YYYY-MM-DD format)",
  "ACTS": ["string"],
  "SUMMARY": "string",
  "RESULT": "string",
  "TYPE": "string",
  "BENCH": "string"
}
```

## Pipeline Architecture

```
Input Documents 
    ↓
Format Detection (PDF/Image)
    ↓
OCR Processing (Multilingual, CPU-optimized)
    ↓
Text Preprocessing & Chunking
    ↓
Embedding Generation (MPNet 768-dim)
    ↓
Vector Storage (ChromaDB - separate collection per PDF)
    ↓
Initial Field Extraction (Rule-based)
    ↓
Self-Healing Analysis (Identify missing/low-confidence fields)
    ↓
Targeted Prompt Generation → Vector Store Re-query → Answer Extraction
    ↓
Cohere Re-ranking (Optional enhancement)
    ↓
Pydantic Validation & Structuring
    ↓
Structured JSON Output
```

## Installation

### Prerequisites
- Python 3.8+
- Git (for cloning)
- Poppler-utils (for PDF to image conversion - required by pdf2image)

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd legal_etl_pipeline
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up environment variables:
   ```bash
   # Required for Cohere re-ranker
   export COHERE_API_KEY="your-cohere-api-key-here"
   ```

4. Install Poppler (Windows):
   - Download from: https://github.com/oschwartz10612/poppler-windows/releases/
   - Extract and add the `bin` directory to your PATH

## Configuration

The pipeline uses `config/pipeline_config.yaml` for configuration:

```yaml
ocr:
  engine: "paddleocr"  # Options: paddleocr, easyocr, tesseract
  lang: ["en", "hi", "ar"]  # Supported languages
  use_gpu: false  # CPU-only as requested
  # ... other OCR settings

embedding:
  model_name: "sentence-transformers/mpnet-base-v2"
  max_seq_length: 512
  batch_size: 32

vectorstore:
  persist_directory: "./chroma_db"
  collection_name_prefix: "legal_doc_"

rerank:
  provider: "cohere"
  model: "rerank-english-v2.0"
  top_k: 10

extraction:
  confidence_threshold: 0.7
  max_retry_attempts: 3
  prompt_templates:
    COURT: "What is the name of the court in this legal document?"
    JUDGE: "Who is the judge presiding over this case?"
    # ... templates for all 15 fields
```

## Usage

### Command Line Interface

```bash
# Process a single document
python main.py --document path/to/legal_document.pdf --output result.json

# Process with custom config
python main.py --document path/to/document.pdf --config config/custom_config.yaml
```

### Programmatic Usage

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

# Get as dictionary
result_dict = result.dict()

# Get as JSON string
result_json = result.json(indent=2)
```

## Components

### 1. OCR Processor (`ocr/processor.py`)
- Supports PaddleOCR, EasyOCR, and Tesseract
- Multilingual support (English, Hindi, Arabic by default)
- PDF to image conversion using pdf2image
- CPU-optimized (no GPU required)

### 2. Embedding Generator (`embedding/generator.py`)
- Uses sentence-transformers with MPNet base model
- 768-dimensional embeddings
- Batch processing for efficiency
- Normalized embeddings for cosine similarity

### 3. Vector Store Manager (`vectorstore/manager.py`)
- ChromaDB backend with persistent storage
- Separate collection per document for isolation
- HNSW indexing for fast similarity search
- Metadata storage for document provenance

### 4. Cohere Re-ranker (`rerank/cohere_reranker.py`)
- Microsoft Cohere's re-ranking API
- Improves relevance of retrieved chunks
- Fallback to original ordering if API fails
- Configurable top-k results

### 5. Field Extractor (`extraction/extractor.py`)
- Rule-based extraction using regex patterns
- Specialized handling for complex fields (PRECEDENTS, ACTS)
- Fallback extraction methods
- Post-processing for improved accuracy

### 6. Self-Healing Extractor (`extraction/self_healing.py`)
- Identifies missing/low-confidence fields
- Generates targeted prompts for each field
- Re-queries vector store using prompt embeddings
- Extracts answers from retrieved chunks
- Validates healed values against schema

### 7. Pydantic Models (`models/legal_document.py`)
- Strict schema validation for all 15 fields
- Custom validators (especially for date format)
- Automatic whitespace stripping
- Forbids extra fields for strict compliance
- Nested models for complex structures (PRECEDENTS)

## Self-Healing Mechanism

The self-healing framework activates when fields are missing or have low confidence after initial extraction:

1. **Field Analysis**: Identifies which fields need healing based on:
   - Empty values
   - Very short content (< 2 characters)
   - Placeholder text (unknown, n/a, etc.)
   - Missing list items for PRECEDENTS/ACTS

2. **Prompt Generation**: Creates field-specific queries:
   - `COURT`: "What is the name of the court in this legal document?"
   - `JUDGE`: "Who is the judge presiding over this case?"
   - `PRECEDENTS`: "What legal precedents are cited in this document? Provide case name, citation number, and paragraph."
   - (Similar templates for all 15 fields)

3. **Vector Store Re-query**:
   - Embeds the prompt using MPNet model
   - Queries ChromaDB for most relevant text chunks
   - Retrieves top-5 semantically similar chunks

4. **Answer Extraction**:
   - Applies field-specific extraction logic to retrieved chunks
   - Uses same patterns as initial extraction but on focused content
   - Validates extracted values for coherence

5. **Validation & Integration**:
   - Checks healed values against field requirements
   - Only accepts values that pass validation
   - Updates extraction with healed values
   - Proceeds to final Pydantic validation

## Performance Considerations

### CPU Optimization
- All models configured for CPU-only operation
- PaddleOCR optimized for CPU processing
- Embedding generation batch-processed for efficiency
- No GPU dependencies

### Memory Management
- ChromaDB persists to disk, minimizing memory usage
- Embedding model loaded once and reused
- Batch processing controls memory footprint

### Scalability
- Separate vector collections per document prevent interference
- Easy to add new document types by extending OCR configs
- Modular design allows component replacement

## Testing

Run the test suite:
```bash
python tests\test_pipeline.py
```

This validates:
- Component imports
- Configuration loading
- Pydantic model validation

## Future Enhancements

1. **Language Expansion**: Add more OCR language packs
2. **Model Optimization**: Quantize embedding models for faster CPU inference
3. **Enhanced Healing**: Add confidence scoring to self-healed values
4. **Batch Processing**: Add support for processing multiple documents
5. **API Interface**: Create REST API service for the pipeline
6. **Document Classification**: Add document type detection for specialized handling

## Troubleshooting

### Common Issues

1. **pdf2image not working**:
   - Ensure Poppler is installed and in PATH
   - On Windows: Add Poppler bin directory to system PATH

2. **COHERE_API_KEY not set**:
   - Set environment variable: `set COHERE_APIKEY=your_key_here` (Windows)
   - Re-ranking will skip if key not available

3. **Module import errors**:
   - Ensure you're running from the project root directory
   - Check that all `__init__.py` files exist in packages

4. **OCR accuracy issues**:
   - Try different OCR engines (paddleocr ↔ easyocr)
   - Adjust DPI in config for better quality
   - Pre-process images for better contrast

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- PaddleOCR team for excellent multilingual OCR
- Sentence-transformers for the MPNet model
- ChromaDB team for open-source vector storage
- Cohere for their re-ranking API
- Pydantic team for data validation framework