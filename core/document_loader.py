"""
Document loader supporting PDF, DOCX, and TXT files with page-level metadata tracking.
Every extracted document retains exact page numbers and source filenames for citation.
"""

import io
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Union
import pypdf
import docx


@dataclass
class Document:
    """Represents a text segment with source and page metadata."""
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "Unknown Document")

    @property
    def page(self) -> int:
        return self.metadata.get("page", 1)

    @property
    def total_pages(self) -> int:
        return self.metadata.get("total_pages", 1)


class DocumentLoader:
    """Handles loading and page-level text extraction from college documents."""

    @staticmethod
    def load_pdf(source: Union[str, io.BytesIO, bytes], filename: str) -> List[Document]:
        """
        Extracts text from a PDF file page by page using pypdf.
        Maintains 1-indexed page numbers in metadata.
        """
        if isinstance(source, bytes):
            stream = io.BytesIO(source)
        elif isinstance(source, str):
            stream = open(source, "rb")
        else:
            stream = source

        try:
            reader = pypdf.PdfReader(stream)
            total_pages = len(reader.pages)
            documents = []

            for page_idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                # Clean whitespace
                cleaned_text = "\n".join(
                    line.strip() for line in text.splitlines() if line.strip()
                )

                if cleaned_text:
                    metadata = {
                        "source": filename,
                        "page": page_idx + 1,
                        "total_pages": total_pages,
                        "file_type": "PDF",
                        "char_count": len(cleaned_text),
                        "page_id": f"{filename}:p{page_idx + 1}"
                    }
                    documents.append(Document(page_content=cleaned_text, metadata=metadata))

            return documents
        finally:
            if isinstance(source, str) and not stream.closed:
                stream.close()

    @staticmethod
    def load_docx(source: Union[str, io.BytesIO, bytes], filename: str) -> List[Document]:
        """
        Extracts text from a DOCX file using python-docx.
        Estimates pages based on word/paragraph chunks (~450 words per page)
        while preserving headings and table text.
        """
        if isinstance(source, bytes):
            stream = io.BytesIO(source)
        elif isinstance(source, str):
            stream = open(source, "rb")
        else:
            stream = source

        try:
            doc = docx.Document(stream)
            elements = []

            for para in doc.paragraphs:
                p_text = para.text.strip()
                if p_text:
                    elements.append(p_text)

            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        elements.append(f"[Table Row]: {row_text}")

            if not elements:
                return []

            # Group into synthetic pages of approx 400 words for page citations
            pages_text = []
            current_page_words = []
            word_count = 0

            for elem in elements:
                words = elem.split()
                if word_count + len(words) > 400 and current_page_words:
                    pages_text.append("\n".join(current_page_words))
                    current_page_words = [elem]
                    word_count = len(words)
                else:
                    current_page_words.append(elem)
                    word_count += len(words)

            if current_page_words:
                pages_text.append("\n".join(current_page_words))

            total_pages = len(pages_text)
            documents = []
            for p_idx, text in enumerate(pages_text):
                metadata = {
                    "source": filename,
                    "page": p_idx + 1,
                    "total_pages": total_pages,
                    "file_type": "DOCX",
                    "char_count": len(text),
                    "page_id": f"{filename}:p{p_idx + 1}"
                }
                documents.append(Document(page_content=text, metadata=metadata))

            return documents
        finally:
            if isinstance(source, str) and not stream.closed:
                stream.close()

    @staticmethod
    def load_txt(source: Union[str, io.BytesIO, bytes], filename: str) -> List[Document]:
        """Loads plain text or markdown files."""
        if isinstance(source, bytes):
            raw_text = source.decode("utf-8", errors="replace")
        elif isinstance(source, str):
            with open(source, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
        else:
            raw_text = source.read().decode("utf-8", errors="replace")

        # Split into approx 2000 character page-like sections
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        if not lines:
            return []

        chunks = []
        curr = []
        c_len = 0
        for l in lines:
            if c_len + len(l) > 1800 and curr:
                chunks.append("\n".join(curr))
                curr = [l]
                c_len = len(l)
            else:
                curr.append(l)
                c_len += len(l)
        if curr:
            chunks.append("\n".join(curr))

        total_pages = len(chunks)
        documents = []
        for idx, chunk_text in enumerate(chunks):
            metadata = {
                "source": filename,
                "page": idx + 1,
                "total_pages": total_pages,
                "file_type": "TXT",
                "char_count": len(chunk_text),
                "page_id": f"{filename}:p{idx + 1}"
            }
            documents.append(Document(page_content=chunk_text, metadata=metadata))

        return documents

    @classmethod
    def load_document(cls, source: Union[str, io.BytesIO, bytes], filename: str) -> List[Document]:
        """Auto-detects document format based on extension and extracts text."""
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            return cls.load_pdf(source, filename)
        elif ext in [".docx", ".doc"]:
            return cls.load_docx(source, filename)
        elif ext in [".txt", ".md"]:
            return cls.load_txt(source, filename)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Only PDF, DOCX, and TXT are supported.")
