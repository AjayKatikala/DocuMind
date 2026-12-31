"""DocuMind web dashboard:  python app.py  ->  http://127.0.0.1:8001

A polished single-page RAG dashboard served with the Python standard library
only -- no installs, no CDN, no API key required. Everything (HTML/CSS/JS/SVG)
is inline in this file, so `python app.py` is the whole setup.

Features
--------
* Paste text, drag-and-drop / pick a .txt/.md file, or load a bundled sample.
* Ask questions and get grounded answers with highlighted [source] citations,
  the retrieved chunks with similarity scores, an extractive summary and
  extracted entities (emails / dates / amounts / names) -- all computed on
  submit, so the page works fully without JavaScript (JS only enhances:
  live counters, FileReader upload, tab switching, copy-answer).
* Offline extractive mode by default; if OPENAI_API_KEY is set and the
  optional LangChain packages are installed, RetrievalQA answers with an LLM
  instead (the dashboard badge shows which mode is active).
* GET /health -> JSON status. All user content is HTML-escaped (XSS-safe).
"""
import html
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from documind.documents import Document, RecursiveCharacterTextSplitter
from documind.qa import RetrievalQA, extract_entities, summarize
from documind.vectorstore import InMemoryVectorStore

BASE_DIR = Path(__file__).resolve().parent
SAMPLES = {
    "sample_policy": ("company_policy.txt",
                      "How many days of paid leave do employees receive?"),
    "sample_notes": ("project_notes.txt",
                     "How does DocuMind answer questions without an API key?"),
}
MAX_BODY_BYTES = 1_200_000          # hard cap on a single POST body
MAX_TEXT_CHARS = 200_000            # pasted / uploaded document cap
MAX_QUESTION_CHARS = 1_000
SUGGESTED_QUESTIONS = [
    "How many days of paid leave do employees receive?",
    "How many sick days are allowed per year?",
    "When was the policy updated and by whom?",
    "What is the work-from-home policy?",
]


def llm_available():
    """True only when RetrievalQA would actually call an LLM."""
    if not os.getenv("OPENAI_API_KEY"):
        return False
    try:
        import langchain_openai  # noqa: F401  (optional dependency)
        return True
    except ImportError:
        return False


LLM_MODE = llm_available()
MODE_LABEL = "LLM · gpt-4o-mini" if LLM_MODE else "Offline · extractive"
MODE_DETAIL = ("LangChain + OpenAI answering over retrieved context."
               if LLM_MODE else
               "Local hashing embeddings + extractive answers. No API key, "
               "no network calls -- set OPENAI_API_KEY (plus the optional "
               "packages) to switch the same chain to an LLM.")


def load_sample(action):
    filename, default_question = SAMPLES[action]
    try:
        text = (BASE_DIR / "sample_docs" / filename).read_text(encoding="utf-8")
    except OSError:
        text = ""
    return text, filename, default_question


def clean_source(name, default="pasted-text"):
    name = os.path.basename((name or "").strip())
    name = re.sub(r"[^A-Za-z0-9._ -]+", "-", name).strip(" .-")[:80]
    return name or default


def analyze(text, question, source):
    """Run the full RAG pipeline once: split -> embed/store -> retrieve ->
    answer, plus summary and entities over the same text."""
    chunks = RecursiveCharacterTextSplitter().split_documents(
        [Document(text, source)])
    store = InMemoryVectorStore()
    store.add_documents(chunks)
    result = RetrievalQA(store).ask(question) if question else None
    hits = store.similarity_search(question, k=4) if question else []
    return {
        "chunks": chunks,
        "result": result,
        "hits": hits,
        "summary": summarize(text),
        "entities": extract_entities(text),
    }


# --------------------------------------------------------------------------
# Inline SVG icons (stroke style, currentColor -- no emoji, no external files)
# --------------------------------------------------------------------------
def _icon(paths, size=20, color="#c4b5fd"):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true" focusable="false">{paths}</svg>')


_ICON_PATHS = {
    "grid": ('<rect x="3" y="3" width="7" height="7" rx="1.5"/>'
             '<rect x="14" y="3" width="7" height="7" rx="1.5"/>'
             '<rect x="3" y="14" width="7" height="7" rx="1.5"/>'
             '<rect x="14" y="14" width="7" height="7" rx="1.5"/>', 18),
    "file": ('<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
             '<path d="M14 3v5h5"/><path d="M9 13h6M9 17h6"/>', 20),
    "layers": ('<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>', 20),
    "vector": ('<circle cx="6" cy="6" r="2.4"/><circle cx="18" cy="7" r="2.4"/>'
               '<circle cx="9" cy="18" r="2.4"/><circle cx="19" cy="17" r="2.4"/>'
               '<path d="M8 7l7.6-.4M7.2 8.2l1.2 7.4M11.3 17.4l5.3-.2M17.6 9.3l1 5.3"/>', 20),
    "search": ('<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>', 20),
    "chat": ('<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>', 20),
    "summary": ('<path d="M8 6h13M8 12h13M8 18h9"/>'
                '<circle cx="4" cy="6" r="1" fill="#c4b5fd"/>'
                '<circle cx="4" cy="12" r="1" fill="#c4b5fd"/>'
                '<circle cx="4" cy="18" r="1" fill="#c4b5fd"/>', 18),
    "tag": ('<path d="M20.6 13.4L11 3H4v7l9.6 10.4a2 2 0 0 0 2.8 0l4.2-4.2a2 2 0 0 0 0-2.8z"/>'
            '<circle cx="8" cy="7" r="1.4"/>', 18),
    "upload": ('<path d="M12 16V5m0 0l-4 4m4-4l4 4"/>'
               '<path d="M3 16v3a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-3"/>', 26),
    "database": ('<ellipse cx="12" cy="5" rx="8" ry="3"/>'
                 '<path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
                 '<path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>', 20),
    "zap": ('<path d="M13 2L3 14h9l-1 8 10-12h-9z"/>', 20),
    "shield": ('<path d="M12 3l7 3v5c0 5-3.4 8.1-7 10-3.6-1.9-7-5-7-10V6z"/>'
               '<path d="M9 12l2 2 4-4"/>', 20),
    "book": ('<path d="M2 4h6a4 4 0 0 1 4 4v12a3 3 0 0 0-3-3H2z"/>'
             '<path d="M22 4h-6a4 4 0 0 0-4 4v12a3 3 0 0 1 3-3h7z"/>', 18),
    "copy": ('<rect x="9" y="9" width="12" height="12" rx="2"/>'
             '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>', 16),
    "spark": ('<path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4z"/>'
              '<path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>', 18),
    "arrow": ('<path d="M5 12h14m-6-6l6 6-6 6"/>', 18),
    "check": ('<circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/>', 18),
    "cpu": ('<rect x="6" y="6" width="12" height="12" rx="2"/>'
            '<rect x="10" y="10" width="4" height="4"/>'
            '<path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>', 18),
    "words": ('<path d="M4 7V5a1 1 0 0 1 1-1h14a1 1 0 0 1 1 1v2"/>'
              '<path d="M12 4v16M9 20h6"/>', 20),
}
_ICON_COLORS = {"file": "#7dd3fc", "upload": "#7dd3fc", "database": "#22d3ee",
                "words": "#34d399", "check": "#34d399", "shield": "#34d399",
                "zap": "#fbbf24", "cpu": "#fbbf24", "arrow": "#5b6b94",
                "copy": "#9aa6c7"}
# Explicit stroke colours (not currentColor) so icons render identically in
# browsers and in print/PDF renderers that ignore currentColor in inline SVG.
ICONS = {name: _icon(paths, size, _ICON_COLORS.get(name, "#c4b5fd"))
         for name, (paths, size) in _ICON_PATHS.items()}
ICONS_WHITE = {name: _icon(paths, size, "#ffffff")
               for name, (paths, size) in _ICON_PATHS.items()}
ICONS_CYAN = {name: _icon(paths, size, "#22d3ee")
              for name, (paths, size) in _ICON_PATHS.items()}


LOGO_SVG = """<svg width="46" height="46" viewBox="0 0 48 48" aria-hidden="true" focusable="false">
<rect x="2" y="2" width="44" height="44" rx="12" fill="#6d5cff"/>
<path d="M2 34a12 12 0 0 0 12 12h20a12 12 0 0 0 12-12V22c-8 7-18 10-28 8-6-1.2-11-4-16-8z" fill="#0ea5c9" opacity="0.55"/>
<path d="M15 12h11l7 7v17a2 2 0 0 1-2 2H15a2 2 0 0 1-2-2V14a2 2 0 0 1 2-2z" fill="#ffffff" opacity="0.95"/>
<path d="M26 12v7h7" fill="#c7d2fe"/>
<path d="M18 25h10M18 30h7" stroke="#5b4bd6" stroke-width="2.4" stroke-linecap="round"/>
<circle cx="31" cy="32" r="5.2" fill="none" stroke="#0891b2" stroke-width="2.6"/>
<path d="M35 36l3.4 3.4" stroke="#0891b2" stroke-width="2.6" stroke-linecap="round"/>
</svg>"""

FAVICON_SVG = LOGO_SVG.replace('width="42" height="42"', 'width="48" height="48"')


# --------------------------------------------------------------------------
# Styles: dark glass dashboard, system fonts only, responsive, reduced-motion
# --------------------------------------------------------------------------
CSS = """
*{box-sizing:border-box}
[hidden]{display:none!important}
html{scroll-behavior:smooth}
body{margin:0;color:#e8ecf8;background:#060a14;
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
 font-size:15.5px;line-height:1.55;
 background-image:radial-gradient(900px 480px at 85% -10%,rgba(124,92,255,.28),rgba(124,92,255,0) 60%),
  radial-gradient(800px 460px at -10% 30%,rgba(34,211,238,.16),rgba(34,211,238,0) 60%),
  linear-gradient(180deg,#070b16 0%,#060a14 100%)}
a{color:#7dd3fc}
:focus-visible{outline:2px solid #22d3ee;outline-offset:2px;border-radius:6px}
.skip{position:absolute;left:-9999px;top:0;background:#12203f;color:#fff;padding:10px 16px;z-index:50;border-radius:0 0 10px 0}
.skip:focus{left:0}
.shell{display:flex;align-items:stretch;min-height:100vh}
/* ---- sidebar ---- */
.sidebar{width:264px;flex:0 0 264px;padding:26px 20px;display:flex;flex-direction:column;gap:22px;
 background:rgba(10,16,32,.72);border-right:1px solid rgba(148,163,255,.14)}
.brand{display:flex;gap:12px;align-items:center}
.brand svg{flex:0 0 auto}
.brand h1{font-size:21px;margin:0;letter-spacing:.2px}
.brand p{margin:1px 0 0;color:#9aa6c7;font-size:12.5px}
.nav{display:flex;flex-direction:column;gap:4px}
.nav a{display:flex;align-items:center;gap:10px;padding:9px 12px;border-radius:10px;
 color:#c3cbE6;text-decoration:none;font-size:14.5px}
.nav a:hover{background:rgba(124,92,255,.14);color:#fff}
.nav a.active{background:linear-gradient(90deg,rgba(124,92,255,.32),rgba(34,211,238,.16));color:#fff}
.side-card{background:rgba(255,255,255,.04);border:1px solid rgba(148,163,255,.16);
 border-radius:14px;padding:14px 15px}
.side-card h2{font-size:11.5px;text-transform:uppercase;letter-spacing:.14em;color:#8b97bd;margin:0 0 9px}
.status{display:flex;align-items:center;gap:8px;font-weight:600;font-size:14.5px}
.dot{width:9px;height:9px;border-radius:50%;background:#34d399;box-shadow:0 0 0 4px rgba(52,211,153,.18)}
.side-card p{margin:8px 0 0;color:#9aa6c7;font-size:13px}
.stack{list-style:none;margin:0;padding:0;font-size:13.5px;color:#c3cbe6}
.stack li{display:flex;flex-direction:column;align-items:flex-start;gap:0;padding:5px 0;border-bottom:1px dashed rgba(148,163,255,.14)}
.stack li:last-child{border-bottom:none}
.stack code{color:#7dd3fc;font-size:12.5px}
.side-foot{margin-top:auto;color:#77839f;font-size:12.5px}
/* ---- main ---- */
.main{flex:1 1 auto;min-width:0;padding:30px 34px 22px;max-width:1220px;margin:0 auto;width:100%}
.hero{position:relative;border-radius:20px;padding:30px 32px 26px;overflow:hidden;
 background:linear-gradient(120deg,rgba(124,92,255,.24),rgba(34,211,238,.10) 55%,rgba(255,255,255,.03));
 border:1px solid rgba(148,163,255,.28);box-shadow:0 18px 44px rgba(0,0,0,.38)}
.hero .eyebrow{display:inline-block;font-size:12px;font-weight:700;
 letter-spacing:.14em;text-transform:uppercase;color:#a5f3fc;
 background:rgba(34,211,238,.12);border:1px solid rgba(34,211,238,.35);
 padding:5px 11px;border-radius:999px}
.hero h2{font-size:33px;line-height:1.16;margin:14px 0 10px;max-width:720px}
.hero h2 .grad{color:#a78bfa}
@media screen{.hero h2 .grad{background:linear-gradient(90deg,#a78bfa,#22d3ee);
 -webkit-background-clip:text;background-clip:text;color:transparent}}
.hero .lede{color:#c3cbe6;max-width:760px;margin:0;font-size:16px}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:13px;color:#dbe4ff;
 background:rgba(6,10,20,.45);border:1px solid rgba(148,163,255,.3);padding:5px 11px;border-radius:999px}
.badge svg{color:#34d399}
.pipeline{display:flex;align-items:center;gap:0;margin-top:24px;flex-wrap:wrap}
.step{flex:1 1 130px;min-width:0;background:rgba(6,10,20,.5);border:1px solid rgba(148,163,255,.24);
 border-radius:14px;padding:13px 14px}
.step .ic{width:38px;height:38px;border-radius:11px;display:flex;align-items:center;justify-content:center;
 background:linear-gradient(135deg,#7c5cff,#22d3ee);color:#fff;margin-bottom:9px}
.step h3{margin:0 0 3px;font-size:14.5px}
.step p{margin:0;color:#9aa6c7;font-size:12.5px;line-height:1.45}
.pipe-arrow{display:flex;align-items:center;padding:0 5px;color:#5b6b94}
/* ---- stat cards ---- */
.stats{display:flex;flex-wrap:wrap;gap:14px;margin:18px 0}
.stat{flex:1 1 190px;min-width:0;background:rgba(255,255,255,.04);border:1px solid rgba(148,163,255,.16);
 border-radius:16px;padding:16px 18px;display:flex;gap:14px;align-items:center}
.stat .ic{width:44px;height:44px;flex:0 0 44px;border-radius:13px;display:flex;align-items:center;
 justify-content:center;background:rgba(124,92,255,.18);color:#a78bfa}
.stat:nth-child(2) .ic{background:rgba(34,211,238,.14);color:#22d3ee}
.stat:nth-child(3) .ic{background:rgba(52,211,153,.13);color:#34d399}
.stat:nth-child(4) .ic{background:rgba(251,191,36,.13);color:#fbbf24}
.stat .num{font-size:23px;font-weight:750;line-height:1.1}
.stat .lbl{color:#9aa6c7;font-size:12.5px}
.stat .sub{color:#77839f;font-size:11.5px}
/* ---- panels ---- */
.work{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}
.panel{background:rgba(13,20,40,.66);border:1px solid rgba(148,163,255,.18);border-radius:18px;
 padding:20px 22px;box-shadow:0 12px 32px rgba(0,0,0,.3)}
.doc-panel{flex:1.25 1 440px;min-width:300px}
.ask-panel{flex:1 1 360px;min-width:300px}
.panel-head{display:flex;align-items:center;gap:11px;margin-bottom:6px}
.panel-head .ic{width:36px;height:36px;border-radius:11px;display:flex;align-items:center;justify-content:center;
 background:linear-gradient(135deg,rgba(124,92,255,.35),rgba(34,211,238,.25));color:#c4b5fd}
.panel-head h2{margin:0;font-size:18px}
.panel-head .hint{margin-left:auto;color:#77839f;font-size:12.5px;text-align:right}
.panel .desc{color:#9aa6c7;font-size:13.5px;margin:2px 0 14px}
.sample-row{display:flex;flex-wrap:wrap;gap:9px;margin-bottom:13px}
.btn{appearance:none;min-height:42px;display:inline-block;text-align:center;border:1px solid rgba(148,163,255,.32);background:rgba(255,255,255,.05);
 color:#e8ecf8;padding:9px 15px;border-radius:11px;font-size:14px;font-weight:600;cursor:pointer;
 font-family:inherit;transition:background .15s,transform .15s}
.btn:hover{background:rgba(124,92,255,.2)}
.btn:active{transform:translateY(1px)}
.btn.primary{min-height:50px;background:linear-gradient(90deg,#7c5cff,#0ea5c9);border:none;color:#fff;
 padding:12px 22px;font-size:15px;box-shadow:0 8px 22px rgba(124,92,255,.38)}
.btn.primary:hover{filter:brightness(1.1)}
.btn.ghost{background:transparent;color:#9aa6c7}
.btn.small{padding:7px 12px;font-size:13px;min-height:36px}
.dropzone{border:1.6px dashed rgba(148,163,255,.4);border-radius:14px;padding:16px;text-align:center;
 color:#9aa6c7;background:rgba(255,255,255,.025);margin-bottom:13px;transition:border-color .15s,background .15s}
.dropzone.drag{border-color:#22d3ee;background:rgba(34,211,238,.1);color:#e8ecf8}
.dropzone svg{color:#7dd3fc}
.dropzone p{margin:6px 0 2px;font-size:14px}
.dropzone .fine{font-size:12px;color:#77839f}
.dropzone label{color:#7dd3fc;font-weight:700;cursor:pointer;text-decoration:underline}
label.field{display:block;font-weight:650;font-size:14px;margin:0 0 7px}
textarea,input[type=text]{width:100%;background:rgba(4,8,18,.72);color:#eef2ff;
 border:1px solid rgba(148,163,255,.3);border-radius:12px;padding:13px 14px;font-size:14.5px;
 font-family:inherit;line-height:1.55}
textarea{min-height:196px;resize:vertical}
textarea:focus,input[type=text]:focus{border-color:#22d3ee;outline:2px solid rgba(34,211,238,.35)}
::placeholder{color:#5f6d8f}
.counters{display:flex;flex-wrap:wrap;gap:16px;color:#8b97bd;font-size:12.5px;margin-top:9px}
.counters b{color:#dbe4ff;font-weight:650}
.source-line{color:#8b97bd;font-size:12.5px;margin-top:5px}
.source-line code{color:#7dd3fc}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 4px}
.chip{appearance:none;cursor:pointer;min-height:36px;font-family:inherit;font-size:13px;color:#c3cbe6;
 background:rgba(124,92,255,.12);border:1px solid rgba(167,139,250,.4);
 padding:7px 12px;border-radius:999px;text-align:left;transition:background .15s}
.chip:hover{background:rgba(124,92,255,.28);color:#fff}
.chips-lbl{font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:#77839f;margin:16px 0 0}
.actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:18px;align-items:center}
.notice{border-radius:13px;padding:13px 16px;margin:0 0 16px;font-size:14px;
 background:rgba(251,191,36,.12);border:1px solid rgba(251,191,36,.45);color:#fde68a}
.notice.info{background:rgba(34,211,238,.1);border-color:rgba(34,211,238,.4);color:#a5f3fc}
/* ---- results ---- */
.results{margin-top:16px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid rgba(148,163,255,.2);padding-bottom:0;margin-bottom:18px}
.tab{appearance:none;min-height:44px;background:none;border:none;border-bottom:2.5px solid transparent;cursor:pointer;
 font-family:inherit;font-size:15px;font-weight:650;color:#9aa6c7;padding:9px 14px;
 display:inline-flex;gap:8px;align-items:center;margin-bottom:-1px}
.tab:hover{color:#fff}
.tab.active{color:#fff;border-bottom-color:#22d3ee}
.answer-card{background:linear-gradient(120deg,rgba(124,92,255,.16),rgba(34,211,238,.07));
 border:1px solid rgba(167,139,250,.4);border-radius:15px;padding:18px 20px}
.answer-q{color:#9aa6c7;font-size:13.5px;margin:0 0 8px}
.answer-q b{color:#dbe4ff}
.answer-text{font-size:16.5px;line-height:1.65;margin:0}
.cite{display:inline-block;background:rgba(34,211,238,.16);border:1px solid rgba(34,211,238,.45);
 color:#7dd3fc;border-radius:6px;padding:0 6px;font-size:12.5px;font-weight:650;white-space:nowrap}
.sources{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:15px}
.sources .lbl{font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:#77839f}
.source-chip{display:inline-flex;gap:7px;align-items:center;background:rgba(52,211,153,.12);
 border:1px solid rgba(52,211,153,.4);color:#a7f3d0;border-radius:999px;padding:5px 12px;font-size:13px;font-weight:600}
.answer-tools{margin-top:14px}
details.chunks{margin-top:16px;border:1px solid rgba(148,163,255,.2);border-radius:13px;padding:4px 16px}
details.chunks summary{cursor:pointer;font-weight:650;padding:11px 0;color:#c3cbe6}
.chunk{border-top:1px dashed rgba(148,163,255,.18);padding:12px 0}
.chunk-meta{display:flex;align-items:center;gap:10px;font-size:12.5px;color:#8b97bd;margin-bottom:6px;flex-wrap:wrap}
.chunk-meta code{color:#7dd3fc}
.score{margin-left:auto;display:flex;align-items:center;gap:8px}
.score-bar{width:90px;height:7px;border-radius:99px;background:rgba(255,255,255,.1);overflow:hidden}
.score-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,#7c5cff,#22d3ee)}
.chunk p{margin:0;color:#c3cbe6;font-size:14px}
.empty{text-align:center;padding:30px 18px;color:#9aa6c7}
.empty .ic{width:56px;height:56px;margin:0 auto 13px;border-radius:17px;display:flex;align-items:center;
 justify-content:center;background:rgba(124,92,255,.14);color:#a78bfa}
.empty h3{margin:0 0 6px;color:#e8ecf8;font-size:16.5px}
.empty p{margin:0 auto;max-width:440px;font-size:14px}
.summary-text{font-size:16px;line-height:1.7;margin:0}
.panel-meta{color:#77839f;font-size:12.5px;margin-top:13px}
.entity-group{margin-bottom:16px}
.entity-group h3{font-size:12.5px;text-transform:uppercase;letter-spacing:.13em;color:#8b97bd;margin:0 0 9px}
.entity-group h3 .n{background:rgba(124,92,255,.25);color:#c4b5fd;border-radius:99px;padding:1px 8px;margin-left:6px;letter-spacing:0}
.entity-chips{display:flex;flex-wrap:wrap;gap:8px}
.entity{background:rgba(255,255,255,.05);border:1px solid rgba(148,163,255,.28);
 border-radius:9px;padding:6px 12px;font-size:13.5px}
.none{color:#77839f;font-size:13.5px}
/* ---- how it works / footer ---- */
.how{margin-top:26px}
.how>h2{font-size:21px;margin:0 0 5px}
.how>.desc{color:#9aa6c7;margin:0 0 16px;max-width:760px}
.how-grid{display:flex;flex-wrap:wrap;gap:14px}
.how-card{flex:1 1 200px;min-width:0;background:rgba(255,255,255,.035);border:1px solid rgba(148,163,255,.16);
 border-radius:16px;padding:18px}
.how-card .ic{width:40px;height:40px;border-radius:12px;display:flex;align-items:center;justify-content:center;
 background:rgba(34,211,238,.13);color:#22d3ee;margin-bottom:11px}
.how-card h3{margin:0 0 6px;font-size:15.5px}
.how-card p{margin:0;color:#9aa6c7;font-size:13.5px}
.how-card code{color:#7dd3fc;font-size:11.5px;overflow-wrap:anywhere}
.arch{margin-top:14px;background:rgba(4,8,18,.6);border:1px solid rgba(148,163,255,.18);
 border-radius:14px;padding:15px 18px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
 font-size:13.5px;color:#c3cbe6;overflow-x:auto;white-space:nowrap}
.arch b{color:#a78bfa;font-weight:650}
footer{display:flex;flex-wrap:wrap;gap:8px 22px;justify-content:space-between;
 margin-top:28px;padding-top:18px;border-top:1px solid rgba(148,163,255,.14);
 color:#77839f;font-size:13px}
/* ---- responsive ---- */
@media (max-width:980px){
 .shell{flex-direction:column}
 .sidebar{width:auto;flex:none;flex-direction:row;flex-wrap:wrap;align-items:center;
  border-right:none;border-bottom:1px solid rgba(148,163,255,.14);padding:16px 20px}
 .nav{flex-direction:row;flex-wrap:wrap}
 .side-card.stack-card,.side-foot{display:none}
 .side-card{flex:1 1 260px}
 .main{padding:20px 16px}
 .hero h2{font-size:26px}
 .pipe-arrow{display:none}
}
@media (prefers-reduced-motion:reduce){
 html{scroll-behavior:auto}
 *,*::before,*::after{transition:none!important;animation:none!important}
}
@media print{.sidebar{position:static}}
input[type=hidden]{display:none}
.btn svg{vertical-align:-4px;margin-right:7px}
.score,.chunk-meta{white-space:nowrap}
.badge,.btn,.chip,.source-chip,.entity{white-space:nowrap}
.btn,.chip,.tab{line-height:1.4}
.chip{display:inline-block}
input[type=text]{min-height:50px}
input[type=file]{color:#9aa6c7;font-size:13px;font-family:inherit;background:rgba(255,255,255,.06);border:1px solid rgba(148,163,255,.3);border-radius:9px;padding:7px 10px}
input[type=file]::file-selector-button{background:rgba(124,92,255,.3);color:#e8ecf8;border:1px solid rgba(167,139,250,.5);border-radius:7px;padding:5px 11px;margin-right:10px;cursor:pointer;font-family:inherit}
"""


# --------------------------------------------------------------------------
# Progressive-enhancement JS. The page is fully functional without it:
# forms post to the server, sample buttons and tabs are submit buttons.
# --------------------------------------------------------------------------
JS = """
(function(){
"use strict";
var text=document.getElementById("doc-text"),q=document.getElementById("question"),
    file=document.getElementById("doc-file"),drop=document.getElementById("dropzone"),
    source=document.getElementById("source-name"),sourceLabel=document.getElementById("source-label"),
    form=document.getElementById("rag-form"),dirty=false;
function words(s){var m=s.trim().match(/\\S+/g);return m?m.length:0;}
function chunks(s){var n=s.replace(/\\s+/g," ").trim().length;
  return n===0?0:(n<=500?1:Math.ceil((n-500)/420)+1);}
function counters(){
  var c=chunks(text.value);
  document.getElementById("count-chars").textContent=text.value.length.toLocaleString();
  document.getElementById("count-words").textContent=words(text.value).toLocaleString();
  document.getElementById("count-chunks").textContent=c.toLocaleString();
  var sc=document.getElementById("stat-chunks");if(sc)sc.textContent=c.toLocaleString();
  var sw=document.getElementById("stat-words");if(sw)sw.textContent=words(text.value).toLocaleString();
}
text.addEventListener("input",function(){dirty=true;counters();});
q.addEventListener("input",function(){dirty=true;});
counters();
function loadFile(f){
  if(!f)return;
  if(!/\\.(txt|md|text)$/i.test(f.name)){
    drop.querySelector("p").textContent="Only .txt and .md files are supported -- please paste the text instead.";
    return;}
  var reader=new FileReader();
  reader.onload=function(){
    text.value=String(reader.result).slice(0,200000);
    source.value=f.name;sourceLabel.textContent=f.name;
    file.value="";dirty=true;counters();q.focus();};
  reader.readAsText(f);
}
file.addEventListener("change",function(){loadFile(file.files[0]);});
["dragenter","dragover"].forEach(function(ev){
  drop.addEventListener(ev,function(e){e.preventDefault();drop.classList.add("drag");});});
["dragleave","drop"].forEach(function(ev){
  drop.addEventListener(ev,function(e){e.preventDefault();drop.classList.remove("drag");});});
drop.addEventListener("drop",function(e){loadFile(e.dataTransfer.files[0]);});
document.querySelectorAll(".chip").forEach(function(chip){
  chip.addEventListener("click",function(e){
    e.preventDefault();q.value=chip.value;dirty=true;q.focus();});});
/* Tabs: switch instantly when results are current; if the user edited the
   document/question since submitting, let the button post so panels refresh. */
document.querySelectorAll(".tab").forEach(function(tab){
  tab.addEventListener("click",function(e){
    if(dirty||!document.querySelector(".results .answer-card,.results .summary-text"))return;
    e.preventDefault();
    document.querySelectorAll(".tab").forEach(function(t){
      t.classList.toggle("active",t===tab);t.setAttribute("aria-selected",t===tab?"true":"false");});
    ["ask","summary","entities"].forEach(function(name){
      document.getElementById("panel-"+name).hidden=(name!==tab.dataset.tab);});
  });});
var copy=document.getElementById("copy-answer");
if(copy){copy.hidden=false;copy.addEventListener("click",function(){
  var el=document.getElementById("answer-text");if(!el)return;
  function done(){copy.textContent="Copied";setTimeout(function(){copy.textContent="Copy answer";},1600);}
  if(navigator.clipboard&&navigator.clipboard.writeText){
    navigator.clipboard.writeText(el.textContent.trim()).then(done,done);}
  else{var r=document.createRange();r.selectNodeContents(el);
    var s=getSelection();s.removeAllRanges();s.addRange(r);
    try{document.execCommand("copy");}catch(err){}done();}
});}
})();
"""


def esc(value):
    return html.escape(str(value), quote=True)


def highlight_citations(answer):
    """Escape first, then wrap [source] markers in a highlighted span."""
    return re.sub(r"\[([^\[\]]{1,80})\]",
                  r'<span class="cite">[\1]</span>', esc(answer))


def sentence_count(text):
    return len([s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
                if s.strip()])


def render(text="", question="", source="pasted-text", analysis=None,
           active_tab="ask", notice="", notice_kind="warn"):
    """Render the whole dashboard. `analysis` is None before the first run."""
    if analysis:
        chunk_count = len(analysis["chunks"])
    elif text.strip():
        chunk_count = len(RecursiveCharacterTextSplitter().split_text(text))
    else:
        chunk_count = 0
    word_count = len(text.split())
    source_count = 1 if text.strip() else 0

    notice_html = (f'<p class="notice {esc(notice_kind)}" role="status">'
                   f'{esc(notice)}</p>') if notice else ""
    chips = "".join(
        f'<button type="submit" class="chip" name="suggested_question" '
        f'value="{esc(q)}">{esc(q)}</button>' for q in SUGGESTED_QUESTIONS)

    # ---- results panels -------------------------------------------------
    if analysis and analysis["result"]:
        result = analysis["result"]
        sources = "".join(
            f'<span class="source-chip">{ICONS["file"]}{esc(s)}</span>'
            for s in result["sources"]) or '<span class="none">No sources</span>'
        chunk_rows = ""
        for doc, score in analysis["hits"]:
            pct = max(4, min(100, round(score * 100)))
            chunk_rows += f"""
            <div class="chunk">
              <div class="chunk-meta"><code>{esc(doc.source)}</code>
                <span>chunk {esc(doc.metadata.get('chunk', 0))}</span>
                <span class="score">similarity {score:.2f}
                  <span class="score-bar"><span class="score-fill" style="display:block;width:{pct}%"></span></span>
                </span></div>
              <p>{esc(doc.text)}</p>
            </div>"""
        chunks_html = (f'<details class="chunks"><summary>Retrieved context '
                       f'({len(analysis["hits"])} chunk(s) the answer is grounded in)'
                       f'</summary>{chunk_rows}</details>') if chunk_rows else ""
        answer_panel = f"""
          <div class="answer-card">
            <p class="answer-q">Question: <b>{esc(question)}</b></p>
            <p class="answer-text" id="answer-text">{highlight_citations(result['answer'])}</p>
            <div class="sources"><span class="lbl">Sources</span>{sources}</div>
            <div class="answer-tools">
              <button type="button" class="btn small ghost" id="copy-answer" hidden>
                {ICONS['copy']} Copy answer</button>
            </div>
          </div>{chunks_html}"""
    elif analysis:
        answer_panel = f"""
          <div class="empty"><div class="ic">{ICONS['chat']}</div>
            <h3>Your document is indexed</h3>
            <p>Summary and entities are ready in the other tabs. Type a question
               above and press <b>Ask DocuMind</b> for a cited answer.</p></div>"""
    else:
        answer_panel = f"""
          <div class="empty"><div class="ic">{ICONS['spark']}</div>
            <h3>Your grounded answer will appear here</h3>
            <p>Load a sample document (or paste your own), ask a question, and
               DocuMind answers only from the retrieved text -- with citations
               you can verify.</p></div>"""

    if analysis:
        summary_panel = f"""
          <p class="summary-text">{esc(analysis['summary'])}</p>
          <p class="panel-meta">Extractive summary of <code>{esc(source)}</code> --
            key sentences selected by term frequency, in original order.</p>"""
        groups = [("Emails", "emails"), ("Dates", "dates"),
                  ("Amounts", "amounts"), ("Names", "names")]
        entity_html = ""
        for label, key in groups:
            values = analysis["entities"].get(key, [])
            chips_e = "".join(f'<span class="entity">{esc(v)}</span>'
                              for v in values) or '<span class="none">None found</span>'
            entity_html += (f'<div class="entity-group"><h3>{label}'
                            f'<span class="n">{len(values)}</span></h3>'
                            f'<div class="entity-chips">{chips_e}</div></div>')
        entities_panel = entity_html + (
            '<p class="panel-meta">Extracted with regular expressions over the '
            'same document text -- no model call needed.</p>')
    else:
        summary_panel = f"""
          <div class="empty"><div class="ic">{ICONS['summary']}</div>
            <h3>No summary yet</h3>
            <p>Press <b>Ask DocuMind</b> or <b>Summarize</b> and an extractive
               summary of the document will appear here.</p></div>"""
        entities_panel = f"""
          <div class="empty"><div class="ic">{ICONS['tag']}</div>
            <h3>No entities yet</h3>
            <p>Emails, dates, amounts and names found in the document will be
               listed here after you run the analysis.</p></div>"""

    def tab(name, label, icon):
        active = " active" if active_tab == name else ""
        selected = "true" if active_tab == name else "false"
        return (f'<button type="submit" class="tab{active}" name="action" '
                f'value="{name}" data-tab="{name}" role="tab" '
                f'aria-selected="{selected}">{icon}{label}</button>')

    def panel(name, inner):
        hidden = "" if active_tab == name else " hidden"
        return f'<section id="panel-{name}" role="tabpanel"{hidden}>{inner}</section>'

    pipeline_steps = [
        ("file", "Load", "Paste, upload or pick a sample .txt / .md document."),
        ("layers", "Split", "500-character chunks with 80 characters of overlap."),
        ("vector", "Embed", "Local hashing embeddings turn text into vectors."),
        ("search", "Retrieve", "Cosine similarity finds the most relevant chunks."),
        ("chat", "Answer", "Grounded answer with [source] citations."),
    ]
    pipeline = ""
    for i, (icon, title, desc) in enumerate(pipeline_steps):
        if i:
            pipeline += f'<div class="pipe-arrow" aria-hidden="true">{ICONS["arrow"]}</div>'
        pipeline += (f'<div class="step"><div class="ic">{ICONS_WHITE[icon]}</div>'
                     f'<h3>{title}</h3><p>{desc}</p></div>')

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DocuMind — GenAI Document Assistant (RAG)</title>
<meta name="description" content="Ask questions over your documents and get grounded answers with citations. Runs fully offline, no API key needed.">
<link rel="icon" href="/favicon.ico" type="image/svg+xml">
<style>{CSS}</style>
</head>
<body>
<a class="skip" href="#main">Skip to main content</a>
<div class="shell">
  <aside class="sidebar">
    <div class="brand">{LOGO_SVG}
      <div><h1>DocuMind</h1><p>GenAI document assistant</p></div>
    </div>
    <nav class="nav" aria-label="Dashboard">
      <a href="#top" class="active">{ICONS['grid']} Dashboard</a>
      <a href="#document">{ICONS['file']} Document</a>
      <a href="#ask">{ICONS['chat']} Ask</a>
      <a href="#results">{ICONS['spark']} Results</a>
      <a href="#how">{ICONS['book']} How it works</a>
    </nav>
    <div class="side-card">
      <h2>Answer mode</h2>
      <div class="status"><span class="dot" aria-hidden="true"></span>{esc(MODE_LABEL)}</div>
      <p>{esc(MODE_DETAIL)}</p>
    </div>
    <div class="side-card stack-card">
      <h2>Under the hood</h2>
      <ul class="stack">
        <li>Splitter <code>RecursiveCharacterTextSplitter</code></li>
        <li>Embeddings <code>HashingEmbeddings</code></li>
        <li>Vector store <code>InMemoryVectorStore</code></li>
        <li>Chain <code>RetrievalQA</code></li>
        <li>Web server <code>http.server</code></li>
      </ul>
    </div>
    <p class="side-foot">Built by Katikala Ajay · Python standard library only ·
      your text never leaves this machine in offline mode.</p>
  </aside>

  <main class="main" id="main">
    <header class="hero" id="top">
      <span class="eyebrow">{ICONS['spark']} Retrieval-Augmented Generation</span>
      <h2>Ask your documents anything.<br>
        <span class="grad">Get answers with receipts.</span></h2>
      <p class="lede">DocuMind splits a document into chunks, embeds them into a
        vector store, retrieves the passages that match your question, and answers
        <strong>only from that text</strong> -- every answer carries its
        <span class="cite">[source]</span> so you can verify it instead of trusting it.</p>
      <div class="badges">
        <span class="badge">{ICONS['check']} No API key required</span>
        <span class="badge">{ICONS['check']} Zero installs · stdlib only</span>
        <span class="badge">{ICONS['shield']} Runs 100% offline</span>
        <span class="badge">{ICONS['zap']} Optional LLM upgrade</span>
      </div>
      <div class="pipeline" aria-label="RAG pipeline: load, split, embed, retrieve, answer">
        {pipeline}
      </div>
    </header>

    <section class="stats" aria-label="Document statistics">
      <div class="stat"><div class="ic">{ICONS['layers']}</div>
        <div><div class="num" id="stat-chunks">{chunk_count}</div>
        <div class="lbl">Chunks indexed</div><div class="sub">500 chars · 80 overlap</div></div></div>
      <div class="stat"><div class="ic">{ICONS['database']}</div>
        <div><div class="num">{source_count}</div>
        <div class="lbl">Source document</div><div class="sub">{esc(source) if source_count else 'none loaded'}</div></div></div>
      <div class="stat"><div class="ic">{ICONS['words']}</div>
        <div><div class="num" id="stat-words">{word_count:,}</div>
        <div class="lbl">Words in document</div><div class="sub">{len(text):,} characters</div></div></div>
      <div class="stat"><div class="ic">{ICONS['cpu']}</div>
        <div><div class="num" style="font-size:17px;padding-top:4px">{esc(MODE_LABEL)}</div>
        <div class="lbl">Answer mode</div><div class="sub">{'LLM over retrieved context' if LLM_MODE else 'extractive · grounded · cited'}</div></div></div>
    </section>

    {notice_html}
    <form id="rag-form" method="post" action="/" enctype="multipart/form-data">
    <input type="hidden" name="source" id="source-name" value="{esc(source)}">
    <div class="work">
      <section class="panel doc-panel" id="document" aria-labelledby="doc-heading">
        <div class="panel-head"><div class="ic">{ICONS['file']}</div>
          <h2 id="doc-heading">Document</h2>
          <span class="hint">samples load &amp; run instantly</span></div>
        <p class="desc">Start with a bundled sample, upload a file, or paste any text --
          a policy, project notes, meeting minutes.</p>
        <div class="sample-row">
          <button type="submit" class="btn" name="action" value="sample_policy">
            {ICONS['file']} Sample: company policy</button>
          <button type="submit" class="btn" name="action" value="sample_notes">
            {ICONS['file']} Sample: project notes</button>
          <button type="submit" class="btn ghost" name="action" value="clear">Clear</button>
        </div>
        <div class="dropzone" id="dropzone">
          {ICONS['upload']}
          <p>Drag &amp; drop a <b>.txt</b> or <b>.md</b> file here, or
            <label for="doc-file">browse your files</label></p>
          <p class="fine">Read locally in your browser (or uploaded to this local
            server without JavaScript) · max {MAX_TEXT_CHARS:,} characters</p>
          <input type="file" id="doc-file" name="document_file"
                 accept=".txt,.md,.text,text/plain,text/markdown"
                 aria-label="Upload a text or markdown document"
                 style="margin-top:10px;max-width:100%">
        </div>
        <label class="field" for="doc-text">Document text</label>
        <textarea id="doc-text" name="text" rows="9" maxlength="{MAX_TEXT_CHARS}"
          placeholder="Paste document text here…"
          aria-describedby="counters source-line">{esc(text)}</textarea>
        <div class="counters" id="counters">
          <span><b id="count-chars">{len(text):,}</b> characters</span>
          <span><b id="count-words">{word_count:,}</b> words</span>
          <span><b id="count-chunks">{chunk_count}</b> chunks</span>
        </div>
        <p class="source-line" id="source-line">Source name for citations:
          <code id="source-label">{esc(source)}</code></p>
      </section>

      <section class="panel ask-panel" id="ask" aria-labelledby="ask-heading">
        <div class="panel-head"><div class="ic">{ICONS['chat']}</div>
          <h2 id="ask-heading">Ask</h2>
          <span class="hint">answers cite their source</span></div>
        <p class="desc">Ask in plain language. DocuMind retrieves the most relevant
          chunks first, then answers from them -- and also prepares a summary and
          entity list for the same document.</p>
        <label class="field" for="question">Your question</label>
        <input type="text" id="question" name="question" value="{esc(question)}"
               maxlength="{MAX_QUESTION_CHARS}" autocomplete="off"
               placeholder="e.g. How many days of paid leave do employees receive?">
        <p class="chips-lbl">Try asking</p>
        <div class="chips">{chips}</div>
        <div class="actions">
          <button type="submit" class="btn primary" name="action" value="ask">
            {ICONS_WHITE['spark']} Ask DocuMind</button>
          <button type="submit" class="btn" name="action" value="summary">
            {ICONS['summary']} Summarize</button>
          <button type="submit" class="btn" name="action" value="entities">
            {ICONS['tag']} Entities</button>
        </div>
        <p class="panel-meta">One click computes all three -- answer, summary and
          entities -- so you can flip between the tabs below.</p>
      </section>
    </div>

    <section class="panel results" id="results" aria-labelledby="results-heading">
      <div class="panel-head"><div class="ic">{ICONS['spark']}</div>
        <h2 id="results-heading">Results</h2>
        <span class="hint">{'grounded in ' + esc(source) if analysis else 'waiting for your first run'}</span></div>
      <div class="tabs" role="tablist" aria-label="Result views">
        {tab('ask', 'Answer', ICONS['chat'])}
        {tab('summary', 'Summary', ICONS['summary'])}
        {tab('entities', 'Entities', ICONS['tag'])}
      </div>
      {panel('ask', answer_panel)}
      {panel('summary', summary_panel)}
      {panel('entities', entities_panel)}
    </section>
    </form>

    <section class="how" id="how" aria-labelledby="how-heading">
      <h2 id="how-heading">How it works</h2>
      <p class="desc">The same architecture as a production LangChain RAG app --
        Document → splitter → embeddings → vector store → RetrievalQA -- implemented
        in dependency-free Python so it runs anywhere, instantly.</p>
      <div class="how-grid">
        <div class="how-card"><div class="ic">{ICONS_CYAN['layers']}</div>
          <h3>Chunking with overlap</h3>
          <p><code>RecursiveCharacterTextSplitter</code> cuts text into 500-character
             chunks with 80 characters shared between neighbours, so an answer that
             straddles a boundary is never lost.</p></div>
        <div class="how-card"><div class="ic">{ICONS_CYAN['vector']}</div>
          <h3>Embeddings &amp; retrieval</h3>
          <p><code>HashingEmbeddings</code> maps each chunk to a vector locally;
             <code>InMemoryVectorStore</code> ranks chunks by cosine similarity to
             your question. Swap in OpenAI embeddings or FAISS without changing
             the interfaces.</p></div>
        <div class="how-card"><div class="ic">{ICONS_CYAN['shield']}</div>
          <h3>Grounded, cited answers</h3>
          <p>The <code>RetrievalQA</code> chain answers only from retrieved context.
             Offline, it extracts the best-matching sentences and cites
             <span class="cite">[source]</span>; with an API key, an LLM writes the
             answer from the same context.</p></div>
        <div class="how-card"><div class="ic">{ICONS_CYAN['zap']}</div>
          <h3>Why RAG?</h3>
          <p>Pasting a whole document into a prompt hits token limits and buries the
             relevant passage. Retrieval fetches just the right chunks -- cheaper,
             focused, and verifiable.</p></div>
      </div>
      <div class="arch" aria-label="Architecture flow">
        <b>Document</b> → RecursiveCharacterTextSplitter → HashingEmbeddings →
        InMemoryVectorStore → <b>RetrievalQA</b> → cited answer
      </div>
    </section>

    <footer>
      <span>DocuMind · built by <b>Katikala Ajay</b> · Python + RAG</span>
      <span>Offline extractive mode by default · optional LangChain + OpenAI ·
        <code>python app.py</code></span>
    </footer>
  </main>
</div>
<script>{JS}</script>
</body>
</html>"""



# --------------------------------------------------------------------------
# HTTP handler (stdlib only)
# --------------------------------------------------------------------------
def parse_multipart(body, boundary):
    """Minimal multipart/form-data parser -> (fields, files).

    files maps field name -> (filename, bytes). Enough for this form and
    dependency-free; malformed parts are ignored rather than fatal.
    """
    fields, files = {}, {}
    delimiter = b"--" + boundary
    for part in body.split(delimiter)[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        header_blob, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        disposition = ""
        for line in header_blob.split(b"\r\n"):
            if line.lower().startswith(b"content-disposition:"):
                disposition = line.decode("utf-8", "replace")
        name_match = re.search(r'name="([^"]+)"', disposition)
        if not name_match:
            continue
        name = name_match.group(1)
        file_match = re.search(r'filename="([^"]*)"', disposition)
        if file_match is not None:
            if file_match.group(1):
                files[name] = (file_match.group(1), data)
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


class Handler(BaseHTTPRequestHandler):
    server_version = "DocuMind/2.0"

    def _send(self, body, content_type="text/html; charset=utf-8", status=200):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; "
            "script-src 'unsafe-inline'; img-src data:; "
            "form-action 'self'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            self._send(json.dumps({
                "status": "ok", "service": "documind",
                "mode": "llm" if LLM_MODE else "offline-extractive",
            }), "application/json")
        elif path == "/favicon.ico":
            self._send(FAVICON_SVG, "image/svg+xml")
        elif path == "/":
            # Preload the policy sample so the dashboard opens ready to ask.
            text, source, question = load_sample("sample_policy")
            self._send(render(text=text, question=question, source=source))
        else:
            self._send("Not found", "text/plain; charset=utf-8", status=404)

    def do_POST(self):
        if urlparse(self.path).path != "/":
            self._send("Not found", "text/plain; charset=utf-8", status=404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send(render(notice="That submission was too large "
                                     f"(limit {MAX_BODY_BYTES:,} bytes). "
                                     "Please paste a shorter document."),
                       status=413)
            return
        body = self.rfile.read(length) if length > 0 else b""
        content_type = self.headers.get("Content-Type", "")
        files = {}
        if content_type.startswith("multipart/form-data"):
            match = re.search(r"boundary=([^;]+)", content_type)
            boundary = match.group(1).strip().strip('"').encode() if match else b""
            fields, files = parse_multipart(body, boundary) if boundary else ({}, {})
        else:
            parsed = parse_qs(body.decode("utf-8", "replace"))
            fields = {key: values[0] for key, values in parsed.items()}

        action = fields.get("action", "ask")
        text = fields.get("text", "")
        question = fields.get("question", "").strip()[:MAX_QUESTION_CHARS]
        source = clean_source(fields.get("source", ""))
        notice, notice_kind = "", "warn"

        if action == "clear":
            self._send(render(notice="Cleared. Load a sample, upload a file, "
                                     "or paste your own document to begin.",
                              notice_kind="info"))
            return

        if fields.get("suggested_question"):
            question = fields["suggested_question"].strip()[:MAX_QUESTION_CHARS]
            action = "ask"

        if action in SAMPLES:
            sample_text, source, default_question = load_sample(action)
            text = sample_text
            question = question or default_question
            action = "ask"
            notice = f"Loaded sample document {source} and ran the analysis."
            notice_kind = "info"

        upload = files.get("document_file")
        if upload:
            filename, data = upload
            if re.search(r"\.(txt|md|text)$", filename, re.IGNORECASE):
                text = data.decode("utf-8", "replace")
                source = clean_source(filename)
                notice = f"Loaded uploaded file {source}."
                notice_kind = "info"
            else:
                notice = ("Only .txt and .md uploads are supported -- "
                          "the file was ignored; paste its text instead.")

        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS]
            notice = (f"Document truncated to the first {MAX_TEXT_CHARS:,} "
                      "characters for this demo.")

        active_tab = action if action in ("ask", "summary", "entities") else "ask"
        if not text.strip():
            self._send(render(
                text="", question=question, source=source, active_tab=active_tab,
                notice=notice or "Add some document text first -- load a sample, "
                                 "upload a .txt/.md file, or paste text -- then ask."))
            return
        if active_tab == "ask" and not question:
            notice = notice or ("Type a question to get a cited answer -- "
                                "meanwhile the summary and entities are ready "
                                "in their tabs.")
        analysis = analyze(text, question, source)
        self._send(render(text=text, question=question, source=source,
                          analysis=analysis, active_tab=active_tab,
                          notice=notice, notice_kind=notice_kind))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8001"))
    print(f"DocuMind dashboard running at http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
