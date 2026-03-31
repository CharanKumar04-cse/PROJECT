"""
Multi-format file parser for the RAG Education Chatbot.
Supports: PDF, DOCX, PPTX, TXT, MD, CSV, XLSX, Images (OCR)
"""

import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_file(file_path: str) -> str:
    """
    Parse a file and extract its text content.
    Automatically detects file type from extension.
    
    Args:
        file_path: Path to the file to parse
        
    Returns:
        Extracted text content as a string
        
    Raises:
        ValueError: If file format is not supported
        FileNotFoundError: If file does not exist
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    ext = Path(file_path).suffix.lower()
    
    parsers = {
        '.pdf': parse_pdf,
        '.docx': parse_docx,
        '.doc': parse_docx,
        '.pptx': parse_pptx,
        '.txt': parse_text,
        '.md': parse_text,
        '.csv': parse_csv,
        '.xlsx': parse_excel,
        '.xls': parse_excel,
        '.png': parse_image,
        '.jpg': parse_image,
        '.jpeg': parse_image,
        '.bmp': parse_image,
        '.tiff': parse_image,
        '.tif': parse_image,
        '.webp': parse_image,
    }
    
    parser = parsers.get(ext)
    if parser is None:
        raise ValueError(
            f"Unsupported file format: '{ext}'. "
            f"Supported formats: {', '.join(sorted(parsers.keys()))}"
        )
    
    try:
        text = parser(file_path)
        text = text.strip()
        if not text:
            logger.warning(f"No text extracted from {file_path}")
            return f"[No readable text content found in {Path(file_path).name}]"
        return text
    except Exception as e:
        logger.error(f"Error parsing {file_path}: {e}")
        raise


def parse_pdf(file_path: str) -> str:
    """Extract text from PDF files."""
    from PyPDF2 import PdfReader
    
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages.append(f"--- Page {i + 1} ---\n{text}")
    
    return "\n\n".join(pages)


def parse_docx(file_path: str) -> str:
    """Extract text from Word documents."""
    from docx import Document
    
    doc = Document(file_path)
    parts = []
    
    # Extract paragraphs
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    
    # Extract text from tables
    for table in doc.tables:
        table_text = []
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells]
            table_text.append(" | ".join(row_text))
        if table_text:
            parts.append("\n".join(table_text))
    
    return "\n\n".join(parts)


def parse_pptx(file_path: str) -> str:
    """Extract text from PowerPoint presentations."""
    from pptx import Presentation
    
    prs = Presentation(file_path)
    slides = []
    
    for i, slide in enumerate(prs.slides):
        slide_parts = [f"--- Slide {i + 1} ---"]
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = paragraph.text.strip()
                    if text:
                        slide_parts.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = [cell.text.strip() for cell in row.cells]
                    slide_parts.append(" | ".join(row_text))
        slides.append("\n".join(slide_parts))
    
    return "\n\n".join(slides)


def parse_text(file_path: str) -> str:
    """Read plain text and markdown files."""
    encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    
    # Fallback: read as binary and decode with errors='replace'
    with open(file_path, 'rb') as f:
        return f.read().decode('utf-8', errors='replace')


def parse_csv(file_path: str) -> str:
    """Extract text from CSV files."""
    import pandas as pd
    
    df = pd.read_csv(file_path)
    
    parts = [f"CSV File: {Path(file_path).name}"]
    parts.append(f"Columns: {', '.join(df.columns.tolist())}")
    parts.append(f"Rows: {len(df)}")
    parts.append("")
    
    # Convert to readable text
    parts.append(df.to_string(index=False))
    
    return "\n".join(parts)


def parse_excel(file_path: str) -> str:
    """Extract text from Excel files."""
    import pandas as pd
    
    xls = pd.ExcelFile(file_path)
    parts = [f"Excel File: {Path(file_path).name}"]
    
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name)
        parts.append(f"\n--- Sheet: {sheet_name} ---")
        parts.append(f"Columns: {', '.join(df.columns.astype(str).tolist())}")
        parts.append(f"Rows: {len(df)}")
        parts.append(df.to_string(index=False))
    
    return "\n\n".join(parts)


def parse_image(file_path: str) -> str:
    """Extract text from images using OCR (Tesseract)."""
    try:
        from PIL import Image
        import pytesseract
        
        image = Image.open(file_path)
        text = pytesseract.image_to_string(image)
        
        if text.strip():
            return f"[OCR extracted from {Path(file_path).name}]\n{text}"
        else:
            return f"[No text detected in image: {Path(file_path).name}]"
    except ImportError:
        return f"[OCR dependencies not available for: {Path(file_path).name}]"
    except Exception as e:
        logger.warning(f"OCR failed for {file_path}: {e}")
        return f"[OCR failed for {Path(file_path).name}: {str(e)}]"


def get_supported_extensions() -> list:
    """Return list of supported file extensions."""
    return [
        '.pdf', '.docx', '.doc', '.pptx',
        '.txt', '.md',
        '.csv', '.xlsx', '.xls',
        '.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'
    ]


def is_supported(filename: str) -> bool:
    """Check if a filename has a supported extension."""
    ext = Path(filename).suffix.lower()
    return ext in get_supported_extensions()
