import json
from .embeddings import HashingEmbeddings, cosine

class InMemoryVectorStore:
    """Minimal vector store with the same shape as LangChain's: add_documents + similarity_search."""
    def __init__(self, embedding=None):
        self.embedding = embedding or HashingEmbeddings()
        self._docs, self._vecs = [], []
    def add_documents(self, docs):
        self._docs.extend(docs)
        self._vecs.extend(self.embedding.embed_documents([d.text for d in docs]))
        return len(docs)
    def similarity_search(self, query, k=4):
        qv = self.embedding.embed_query(query)
        scored = sorted(((cosine(qv, v), d) for v, d in zip(self._vecs, self._docs)),
                        key=lambda x: x[0], reverse=True)
        return [(d, round(s, 4)) for s, d in scored[:k] if s > 0]
    def save(self, path):
        data = [{"text": d.text, "source": d.source, "metadata": d.metadata} for d in self._docs]
        with open(path, "w", encoding="utf-8") as f: json.dump(data, f)
    @classmethod
    def load(cls, path):
        from .documents import Document
        store = cls()
        with open(path, encoding="utf-8") as f: data = json.load(f)
        store.add_documents([Document(d["text"], d["source"], d.get("metadata", {})) for d in data])
        return store
    def __len__(self): return len(self._docs)
