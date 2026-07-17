"""
OCR Processor Module
Handles text extraction using Docling for intelligent document parsing.

Pipeline parameters (threads, batch sizes, image scale) are auto-tuned
based on the system's available RAM and CPU cores at runtime.
"""

import logging
import os
from typing import Union, Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


def _detect_system_params() -> Dict[str, Any]:
    """
    Detect system hardware and compute optimal Docling pipeline parameters.
    
    Strategy:
        - Reserve ~4 GB for the OS and other processes.
        - Use the remaining "available" RAM to decide how aggressively to
          batch and at what image resolution.
        - Scale CPU threads to leave 1 core free for the main process.
    
    Returns:
        Dictionary with keys: num_threads, images_scale, ocr_batch_size,
        layout_batch_size, table_batch_size, page_by_page (bool).
    """
    import psutil

    total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    available_ram_gb = psutil.virtual_memory().available / (1024 ** 3)
    cpu_cores = os.cpu_count() or 1

    # --------------- Threads ---------------
    # Leave 1 core free; cap at 8 (ONNX shows diminishing returns beyond that)
    num_threads = max(1, min(cpu_cores - 1, 8))

    # --------------- Image Scale ---------------
    # Higher scale = better OCR accuracy but more memory per page.
    # Each page at scale 1.0 ≈ 25-35 MB in memory (2500×3500 RGBA).
    if available_ram_gb >= 24:
        images_scale = 1.0       # Full resolution
    elif available_ram_gb >= 16:
        images_scale = 0.8       # Slight downscale
    elif available_ram_gb >= 8:
        images_scale = 0.6       # Moderate downscale
    else:
        images_scale = 0.4       # Minimum — original fallback

    # --------------- Batch Sizes ---------------
    # Batch size = how many page regions are processed in one ONNX forward pass.
    # Each batch item ≈ 50-100 MB GPU/CPU memory depending on model.
    if available_ram_gb >= 24:
        batch_size = 16
    elif available_ram_gb >= 16:
        batch_size = 8
    elif available_ram_gb >= 8:
        batch_size = 4
    elif available_ram_gb >= 4:
        batch_size = 2
    else:
        batch_size = 1           # Minimum — original fallback

    # --------------- Page-by-Page Mode ---------------
    # On low-memory systems, process one page at a time to avoid OOM.
    # On high-memory systems, let Docling process the full document at once.
    page_by_page = available_ram_gb < 16

    params = {
        "num_threads": num_threads,
        "images_scale": images_scale,
        "ocr_batch_size": batch_size,
        "layout_batch_size": batch_size,
        "table_batch_size": batch_size,
        "page_by_page": page_by_page,
    }

    logger.info(
        f"System: {total_ram_gb:.1f} GB RAM ({available_ram_gb:.1f} GB available), "
        f"{cpu_cores} CPU cores → Auto-tuned params: threads={num_threads}, "
        f"images_scale={images_scale}, batch_size={batch_size}, "
        f"page_by_page={page_by_page}"
    )

    return params


class OCRProcessor:
    """OCR processor for extracting text from documents using Docling"""
    
    def __init__(self, ocr_config: dict):
        """Initialize OCR processor with configuration"""
        self.config = ocr_config
        self.engine = ocr_config.get('engine', 'docling')
        self.lang = ocr_config.get('lang', ['en'])
        
        if self.engine != 'docling':
            logger.warning(f"Engine requested was {self.engine}, but only docling is supported in this fully-local version.")
            self.engine = 'docling'

        # Detect system capabilities and auto-tune pipeline parameters.
        # Config overrides are respected: if a key exists in ocr_config, it wins.
        self._sys_params = _detect_system_params()
        for key in self._sys_params:
            if key in ocr_config:
                self._sys_params[key] = ocr_config[key]
                logger.info(f"Config override: {key} = {ocr_config[key]}")
            
        logger.info(f"OCR Processor initialized with engine: {self.engine}")
        
    def extract_text(self, document_path: Union[str, Path]) -> str:
        """
        Extract text from a document using Docling
        
        Args:
            document_path: Path to the document (PDF, DOCX, image)
            
        Returns:
            Extracted text as markdown string
        """
        document_path = Path(document_path)
        
        if not document_path.exists():
            raise FileNotFoundError(f"Document not found: {document_path}")
        
        logger.info(f"Extracting text from {document_path} using Docling...")
        
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
            from docling.datamodel.pipeline_options import PdfPipelineOptions, AcceleratorOptions
            
            # Auto-tuned parameters based on system hardware
            p = self._sys_params
            pipeline_options = PdfPipelineOptions(
                accelerator_options=AcceleratorOptions(num_threads=p["num_threads"])
            )
            pipeline_options.images_scale = p["images_scale"]
            pipeline_options.ocr_batch_size = p["ocr_batch_size"]
            pipeline_options.layout_batch_size = p["layout_batch_size"]
            pipeline_options.table_batch_size = p["table_batch_size"]
            
            # Initialize converter
            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_cls=StandardPdfPipeline,
                        pipeline_options=pipeline_options
                    )
                }
            )
            
            # On low-memory systems, process page-by-page to avoid OOM.
            # On high-memory systems, process the full document at once (faster).
            if p["page_by_page"]:
                text = self._convert_page_by_page(converter, document_path)
            else:
                text = self._convert_full_document(converter, document_path)
            
            logger.info(f"Successfully extracted {len(text)} characters from {document_path}")
            return text
            
        except ImportError:
            logger.error("docling is not installed. Please run: pip install docling")
            raise
        except Exception as e:
            logger.error(f"Failed to extract text from {document_path}: {e}")
            raise

    def _convert_page_by_page(self, converter, document_path: Path) -> str:
        """Convert PDF page-by-page (low-memory mode)"""
        full_text = []
        try:
            import pypdfium2 as pdfium
            pdf_doc = pdfium.PdfDocument(document_path)
            total_pages = len(pdf_doc)
            pdf_doc.close()
            
            for page_num in range(1, total_pages + 1):
                logger.info(f"Processing page {page_num}/{total_pages}...")
                try:
                    result = converter.convert(document_path, page_range=(page_num, page_num))
                    full_text.append(result.document.export_to_markdown())
                except Exception as page_e:
                    logger.error(f"Error on page {page_num}: {str(page_e)}")
                    continue
            
            return "\n\n".join(full_text)
        except ImportError:
            logger.warning("pypdfium2 not found, falling back to full conversion.")
            return self._convert_full_document(converter, document_path)

    def _convert_full_document(self, converter, document_path: Path) -> str:
        """Convert the entire PDF in a single pass (high-memory mode, faster)"""
        result = converter.convert(document_path)
        return result.document.export_to_markdown()


# Convenience function for direct usage
def extract_text_from_document(document_path: Union[str, Path], 
                             ocr_config: dict = None) -> str:
    """
    Convenience function to extract text from a document
    """
    if ocr_config is None:
        ocr_config = {'engine': 'docling', 'lang': ['en']}
    
    processor = OCRProcessor(ocr_config)
    return processor.extract_text(document_path)