"""
Text chunking module with recursive character splitting and metadata preservation.
Ensures every chunk retains the source document name, exact page number, and chunk index.
"""

from typing import List, Dict, Any
from core.document_loader import Document


class RecursiveCharacterChunker:
    """
    Recursively splits documents into chunks of target size with overlap,
    preserving exact page-level citations and paragraph structures.
    """

    def __init__(
        self,
        chunk_size: int = 650,
        chunk_overlap: int = 100,
        separators: List[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", "; ", ", ", " ", ""]

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursive splitting implementation."""
        final_chunks = []
        separator = separators[-1]
        new_separators = []

        for i, _s in enumerate(separators):
            if _s == "":
                separator = _s
                break
            if _s in text:
                separator = _s
                new_separators = separators[i + 1:]
                break

        splits = text.split(separator) if separator else list(text)

        good_splits = []
        for s in splits:
            if separator and s:
                good_splits.append(s)
            elif s:
                good_splits.append(s)

        # Merge splits up to chunk_size with overlap
        current_chunk = []
        current_len = 0

        for s in good_splits:
            s_len = len(s)
            sep_len = len(separator) if current_chunk else 0

            if current_len + s_len + sep_len > self.chunk_size and current_chunk:
                merged = separator.join(current_chunk).strip()
                if len(merged) > self.chunk_size and new_separators:
                    # Recurse further down with finer separators
                    sub_chunks = self._split_text(merged, new_separators)
                    final_chunks.extend(sub_chunks)
                else:
                    final_chunks.append(merged)

                # Keep overlap elements from the end
                overlap_tokens = []
                overlap_len = 0
                for item in reversed(current_chunk):
                    if overlap_len + len(item) + len(separator) <= self.chunk_overlap:
                        overlap_tokens.insert(0, item)
                        overlap_len += len(item) + len(separator)
                    else:
                        break
                current_chunk = overlap_tokens
                current_len = overlap_len

            current_chunk.append(s)
            current_len += s_len + (len(separator) if len(current_chunk) > 1 else 0)

        if current_chunk:
            merged = separator.join(current_chunk).strip()
            if merged:
                if len(merged) > self.chunk_size and new_separators:
                    final_chunks.extend(self._split_text(merged, new_separators))
                else:
                    final_chunks.append(merged)

        return [c for c in final_chunks if c and len(c.strip()) > 20]

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Takes page-level documents and splits each page into multiple chunks,
        strictly maintaining the page number and document name in metadata.
        """
        all_chunks: List[Document] = []
        global_chunk_idx = 0

        for doc in documents:
            text = doc.page_content.strip()
            if not text:
                continue

            page_num = doc.metadata.get("page", 1)
            source = doc.metadata.get("source", "Unknown Document")
            total_pages = doc.metadata.get("total_pages", 1)
            file_type = doc.metadata.get("file_type", "Unknown")

            # If text is already shorter than chunk_size, keep as a single chunk
            if len(text) <= self.chunk_size:
                raw_chunks = [text]
            else:
                raw_chunks = self._split_text(text, self.separators)

            for page_chunk_idx, chunk_text in enumerate(raw_chunks):
                # Extract first line as a potential section heading hint
                first_line = chunk_text.splitlines()[0][:80].strip()

                chunk_metadata: Dict[str, Any] = {
                    "source": source,
                    "page": page_num,
                    "total_pages": total_pages,
                    "chunk_id": f"{source}:p{page_num}:c{page_chunk_idx + 1}",
                    "chunk_index": global_chunk_idx,
                    "page_chunk_index": page_chunk_idx + 1,
                    "char_count": len(chunk_text),
                    "section_hint": first_line,
                    "file_type": file_type
                }

                chunk_doc = Document(page_content=chunk_text, metadata=chunk_metadata)
                all_chunks.append(chunk_doc)
                global_chunk_idx += 1

        return all_chunks
