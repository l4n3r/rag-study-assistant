"""PDF pages, saved HTML articles, TXT and timestamped video transcripts."""
import hashlib
import re
import docx2txt
from pathlib import Path
from bs4 import BeautifulSoup
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.config import CHUNK_SIZE, CHUNK_OVERLAP


def load_documents(paths):
    docs = []
    for path in map(Path, paths):
        meta = {"source": path.name, "file_hash": hashlib.sha256(path.read_bytes()).hexdigest()}
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            for page, content in enumerate(PdfReader(path).pages, 1):
                docs.append(Document(page_content=content.extract_text() or "",
                                     metadata={**meta, "type": "PDF", "page": page}))
        elif suffix == ".docx":
            docs.append(Document(page_content=docx2txt.process(str(path)),
                                 metadata={**meta, "type": "DOCX"}))
        elif suffix in {".html", ".htm"}:
            soup = BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            docs.append(Document(page_content=soup.get_text("\n", strip=True),
                                 metadata={**meta, "type": "HTML"}))
        elif suffix == ".txt":
            text = path.read_text(encoding="utf-8-sig")
            if path.name.lower().endswith(".transcript.txt"):
                # Split before each cue, retaining continuation lines with its timestamp.
                for segment in re.split(r"(?m)(?=^\[\d{2}:\d{2}(?::\d{2})?\])", text):
                    match = re.match(r"\[([\d:]+)\]\s*(.*)", segment, re.S)
                    if segment.strip():
                        docs.append(Document(page_content=match[2].strip() if match else segment.strip(),
                                             metadata={**meta, "type": "Transcript",
                                                       "timestamp": match[1] if match else "unknown"}))
            else:
                docs.append(Document(page_content=text, metadata={**meta, "type": "TXT"}))
        else:
            raise ValueError(f"Unsupported file: {path.name}")
    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise ValueError("No text found. Scanned PDFs need OCR first.")
    return docs


def split_documents(docs, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not 200 <= size <= 800 or not 0 <= overlap < size:
        raise ValueError("Use size 200..800 and overlap smaller than size.")
    chunks = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                             add_start_index=True).split_documents(docs)
    for doc in chunks:
        doc.metadata.update(size=size, overlap=overlap)
        content = repr(sorted(doc.metadata.items())) + doc.page_content
        doc.metadata["chunk_id"] = hashlib.sha256(content.encode()).hexdigest()
    return chunks


def load_and_split(paths, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    return split_documents(load_documents(paths), size, overlap)
