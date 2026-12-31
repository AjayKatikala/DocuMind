from dataclasses import dataclass, field

@dataclass
class Document:
    text: str
    source: str = "inline"
    metadata: dict = field(default_factory=dict)

class RecursiveCharacterTextSplitter:
    """LangChain-style splitter: prefer paragraph/sentence boundaries, keep overlap."""
    def __init__(self, chunk_size=500, chunk_overlap=80):
        if chunk_overlap >= chunk_size: raise ValueError("overlap must be < chunk_size")
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
    def split_text(self, text):
        text = " ".join(text.split())
        if len(text) <= self.chunk_size: return [text] if text else []
        chunks, start = [], 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
                if cut > start: end = cut + 1
            chunks.append(text[start:end].strip())
            if end >= len(text): break
            start = max(end - self.chunk_overlap, start + 1)
        return [c for c in chunks if c]
    def split_documents(self, docs):
        out = []
        for d in docs:
            for i, chunk in enumerate(self.split_text(d.text)):
                out.append(Document(chunk, d.source, {**d.metadata, "chunk": i}))
        return out

def load_text_file(path):
    from pathlib import Path
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader  # optional dependency
        except ImportError as e:
            raise RuntimeError("PDF support needs: pip install pypdf") from e
        text = "\n".join((page.extract_text() or "") for page in PdfReader(str(p)).pages)
    else:
        text = p.read_text(encoding="utf-8", errors="ignore")
    return Document(text, source=p.name)
