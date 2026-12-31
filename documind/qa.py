import os, re
from .documents import RecursiveCharacterTextSplitter, load_text_file
from .embeddings import tokenize
from .vectorstore import InMemoryVectorStore

class RetrievalQA:
    """RAG chain: retrieve relevant chunks, then answer.
    With OPENAI_API_KEY + langchain installed it can call an LLM; without any key it
    falls back to extractive answering (best-matching sentences + citations), so the
    project always runs offline."""
    def __init__(self, store=None, k=4):
        self.store = store or InMemoryVectorStore()
        self.k = k
    def ingest(self, paths):
        splitter = RecursiveCharacterTextSplitter()
        docs = [load_text_file(p) for p in paths]
        return self.store.add_documents(splitter.split_documents(docs))
    def _llm_answer(self, question, contexts):
        if not os.getenv("OPENAI_API_KEY"): return None
        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.prompts import ChatPromptTemplate
        except ImportError:
            return None
        prompt = ChatPromptTemplate.from_template(
            "Answer using only this context. Cite sources like [source].\nContext:\n{context}\n\nQuestion: {question}")
        chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0)
        context = "\n\n".join(f"[{d.source}] {d.text}" for d, _ in contexts)
        return chain.invoke({"context": context, "question": question}).content
    def ask(self, question):
        hits = self.store.similarity_search(question, k=self.k)
        if not hits:
            return {"answer": "I could not find anything relevant in the documents.", "sources": []}
        llm = self._llm_answer(question, hits)
        if llm:
            return {"answer": llm, "sources": [d.source for d, _ in hits]}
        # Extractive fallback: pick sentences containing the most question keywords.
        keywords = set(tokenize(question))
        sentences = []
        for doc, score in hits:
            for sent in re.split(r"(?<=[.!?])\s+", doc.text):
                overlap = len(keywords & set(tokenize(sent)))
                if overlap: sentences.append((overlap, score, sent.strip(), doc.source))
        sentences.sort(reverse=True)
        picked, seen = [], set()
        for _, _, sent, source in sentences:
            if sent not in seen:
                picked.append(f"{sent} [{source}]"); seen.add(sent)
            if len(picked) == 3: break
        answer = " ".join(picked) if picked else hits[0][0].text
        return {"answer": answer, "sources": sorted({d.source for d, _ in hits})}

def summarize(text, max_sentences=3):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s.strip()]
    if len(sentences) <= max_sentences: return " ".join(sentences)
    freq = {}
    for tok in tokenize(text): freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(sentences, key=lambda s: sum(freq.get(t, 0) for t in tokenize(s)), reverse=True)
    chosen = [s for s in sentences if s in ranked[:max_sentences]]
    return " ".join(chosen)

def extract_entities(text):
    return {
        "emails": sorted(set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text))),
        "dates": sorted(set(re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b", text))),
        "amounts": sorted(set(re.findall(r"(?:₹|Rs\.?|\$)\s?[\d,]+(?:\.\d+)?", text))),
        "names": sorted(set(re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", text))),
    }
