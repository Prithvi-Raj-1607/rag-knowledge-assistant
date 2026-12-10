
from pathlib import Path

import pymupdf
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def load_pdf(file_path: str) -> list[dict]:
    """Extract text from each PDF page."""
    documents = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": Path(file_path).name,
                        "file_type": "pdf",
                        "page": page_number,
                    },
                })

    return documents


def load_txt(file_path: str) -> list[dict]:
    """Extract text from a TXT file."""
    text = Path(file_path).read_text(
        encoding="utf-8",
        errors="replace"
    ).strip()

    if not text:
        return []

    return [{
        "text": text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "txt",
            "page": None,
        },
    }]


def load_docx(file_path: str) -> list[dict]:
    """Extract paragraphs from a DOCX file."""
    document = Document(file_path)

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    text = "\n".join(paragraphs)

    if not text:
        return []

    return [{
        "text": text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "docx",
            "page": None,
        },
    }]


def load_document(file_path: str) -> list[dict]:
    """Load a supported document based on its extension."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {SUPPORTED_EXTENSIONS}"
        )

    loaders = {
        ".pdf": load_pdf,
        ".txt": load_txt,
        ".docx": load_docx,
    }

    return loaders[extension](str(path))
