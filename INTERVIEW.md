# DocuMind — Interview Explanation (read this, then explain in your own words)

**30-second pitch:** "DocuMind is a RAG-based document assistant. It splits documents into
chunks, converts them to embeddings, stores them in a vector store, and when you ask a
question it retrieves the most relevant chunks and answers from that context with citations.
It also runs fully offline without an API key using local embeddings and extractive answers."

**RAG in one line:** Retrieval-Augmented Generation = first *retrieve* relevant text from
your documents, then *generate* the answer using only that text — this reduces hallucination
and lets the model answer about private/new documents it was never trained on.

**Key points to mention:**
- Chunking with overlap (500/80) so an answer spanning a chunk boundary is not lost.
- Embeddings turn text into vectors; similar meaning → vectors pointing the same way,
  measured with cosine similarity.
- The design mirrors LangChain (Document, splitter, embeddings, vector store, RetrievalQA),
  so swapping local hashing embeddings for OpenAI embeddings, or the in-memory store for
  FAISS/Chroma, is a small change — the interfaces stay the same.
- Fallback matters: no API key → extractive answering still returns grounded, cited answers.
- Evaluation idea: check that retrieved chunks actually contain the answer (retrieval
  accuracy) before blaming the LLM.

**Likely questions:** Why not just paste the whole document into the prompt? (Token limits,
cost, and worse focus.) What is a vector database? (Stores embeddings and searches by
similarity.) How do you stop hallucinations? (Answer only from retrieved context + citations.)

**Frontend note:** "The web UI is a single-file dashboard in `app.py` — Python's
`http.server` serves inline HTML/CSS/JS, so there is no build step, no framework and
no CDN. It is server-rendered and works without JavaScript (forms post text +
question; the server runs the whole pipeline and returns answer, summary and
entities); JavaScript only enhances it with drag-and-drop file reading, live
counters and tab switching. That progressive-enhancement choice keeps the demo
runnable anywhere with just `python app.py`, and all user content is HTML-escaped
so pasted documents cannot inject markup."
