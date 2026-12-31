import unittest
from pathlib import Path
from documind.documents import Document, RecursiveCharacterTextSplitter
from documind.embeddings import HashingEmbeddings, cosine
from documind.qa import RetrievalQA, summarize, extract_entities
from documind.vectorstore import InMemoryVectorStore

SAMPLE = Path(__file__).resolve().parent.parent / "sample_docs"

class TestDocuMind(unittest.TestCase):
    def test_splitter_overlap_and_size(self):
        chunks = RecursiveCharacterTextSplitter(120, 20).split_text("word " * 200)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 130 for c in chunks))
    def test_embeddings_similarity(self):
        emb = HashingEmbeddings()
        self.assertGreater(cosine(emb.embed("paid leave policy"), emb.embed("leave policy days")),
                           cosine(emb.embed("paid leave policy"), emb.embed("quantum physics")))
    def test_rag_answer_with_sources_no_api_key(self):
        qa = RetrievalQA(); qa.ingest([str(SAMPLE / "company_policy.txt")])
        result = qa.ask("How many days of paid leave do employees receive?")
        self.assertIn("18 days", result["answer"])
        self.assertIn("company_policy.txt", result["sources"])
    def test_vectorstore_roundtrip(self):
        store = InMemoryVectorStore()
        store.add_documents([Document("Django is a Python web framework.", "a.txt")])
        hits = store.similarity_search("Python web framework")
        self.assertEqual(hits[0][0].source, "a.txt")
    def test_summarize_and_entities(self):
        text = (SAMPLE / "company_policy.txt").read_text()
        self.assertTrue(summarize(text))
        entities = extract_entities(text)
        self.assertIn("hr@smartcart.example", entities["emails"])

if __name__ == "__main__":
    unittest.main()
