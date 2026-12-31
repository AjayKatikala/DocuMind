import argparse, sys
from .documents import load_text_file
from .qa import RetrievalQA, summarize, extract_entities

def main(argv=None):
    parser = argparse.ArgumentParser(prog="documind", description="Ask questions over your documents (RAG, works offline).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("files", nargs="+")
    s = sub.add_parser("summarize"); s.add_argument("file")
    e = sub.add_parser("entities"); e.add_argument("file")
    args = parser.parse_args(argv)
    if args.cmd == "ask":
        qa = RetrievalQA(); n = qa.ingest(args.files)
        result = qa.ask(args.question)
        print(f"(indexed {n} chunks from {len(args.files)} file(s))\n")
        print(result["answer"])
        if result["sources"]: print("\nSources:", ", ".join(result["sources"]))
    elif args.cmd == "summarize":
        print(summarize(load_text_file(args.file).text))
    elif args.cmd == "entities":
        for key, values in extract_entities(load_text_file(args.file).text).items():
            print(f"{key}: {', '.join(values) if values else '-'}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
