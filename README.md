# DocuMind — GenAI Document Assistant (RAG)

A runnable Retrieval-Augmented Generation (RAG) project by **Katikala Ajay**: ask
questions over your documents and get answers **with sources**. Python, LangChain-style
architecture (Document → text splitter → embeddings → vector store → RetrievalQA chain).

**It runs with no API key and no installs** (standard library only): local hashing
embeddings + extractive answering. If `OPENAI_API_KEY` is set and the optional LangChain
packages are installed, the same chain answers with an LLM instead.

## Run it
```bash
# Ask a question over the sample docs
python -m documind.cli ask "How many days of paid leave do employees receive?" sample_docs/company_policy.txt

# Summarise / extract entities (emails, dates, amounts, names)
python -m documind.cli summarize sample_docs/company_policy.txt
python -m documind.cli entities sample_docs/company_policy.txt

# Web UI dashboard
python app.py          # http://127.0.0.1:8001
```

## Web UI dashboard
`python app.py` serves a polished single-page dashboard from the standard library
only (`http.server`) — all HTML/CSS/JS/SVG is inline in `app.py`, so there is
nothing to install and no CDN or API key is needed.

- **Sidebar + hero** explaining the RAG pipeline (Load → Split → Embed → Retrieve →
  Answer), with a live **answer-mode badge**: *Offline · extractive* by default, or
  *LLM · gpt-4o-mini* when `OPENAI_API_KEY` and the optional LangChain packages are
  present.
- **Stat cards**: chunks indexed, source document, word/character counts, answer mode.
- **Document panel**: one-click sample documents (`company_policy.txt`,
  `project_notes.txt` — loaded and analysed instantly), drag-and-drop or file-picker
  upload for `.txt`/`.md` (read in the browser via `FileReader`, and also accepted
  server-side as a multipart upload so it works without JavaScript), paste-text area
  with live character/word/chunk counters.
- **Ask panel**: question input with suggested-question chips.
- **Results tabs** — one submit computes all three: **Answer** (grounded answer with
  highlighted `[source]` citations, source chips, copy button, and the retrieved
  chunks with cosine-similarity scores), **Summary** (extractive), and **Entities**
  (emails, dates, amounts, names).
- Dark glass theme, responsive layout, accessible labels/focus states,
  `prefers-reduced-motion` support, XSS-safe escaping of all user content,
  size limits on pasted/uploaded text, and a `GET /health` JSON endpoint.
  The page is fully functional without JavaScript; JS only enhances it.

## Optional: real LLM + PDF support
```bash
pip install -r requirements-optional.txt
set OPENAI_API_KEY=...        # Windows cmd; use export on macOS/Linux
python -m documind.cli ask "Summarise this" yourfile.pdf
```

## Tests
```bash
python -m unittest discover -s tests -v
```

## How it works
1. **Load** — `.txt`/`.md` natively, `.pdf` via optional `pypdf`.
2. **Split** — `RecursiveCharacterTextSplitter` (500-char chunks, 80 overlap) so context
   is not cut mid-sentence.
3. **Embed** — `HashingEmbeddings` locally (deterministic, offline); swappable for
   OpenAI/LangChain embeddings.
4. **Store & retrieve** — `InMemoryVectorStore.similarity_search` (cosine similarity),
   with JSON save/load.
5. **Answer** — LLM with retrieved context if a key is present; otherwise extractive
   sentence selection with `[source]` citations, so answers stay grounded in the documents.
