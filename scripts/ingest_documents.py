"""Ingest PDF and TXT documents into PostgreSQL pgvector."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.rag.document_ingestion import ingest_folder
from app.services.rag.rag_repository import ensure_schema


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Embed PDF/TXT files locally and store them in pgvector."
    )
    parser.add_argument(
        "folder",
        help="Folder containing PDF and TXT documents to ingest.",
    )
    args = parser.parse_args(argv)

    ensure_schema()
    summary = ingest_folder(args.folder)
    print(f"Folder: {summary['folder']}")
    print(f"Documents found: {summary['document_count']}")
    print(f"Documents ingested: {summary['ingested_count']}")
    print(f"Chunks stored: {summary['chunk_count']}")
    print(f"Embedding dimensions: {summary['embedding_dimensions']}")
    for document in summary["documents"]:
        print(
            f"OK  {document['source']}: {document['chunk_count']} chunk(s)"
        )
    for failure in summary["failures"]:
        print(f"FAIL  {failure['path']}: {failure['error']}", file=sys.stderr)

    if summary["failures"] or summary["document_count"] == 0:
        if summary["document_count"] == 0:
            print("No PDF or TXT files were found in the folder.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Document ingestion failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
