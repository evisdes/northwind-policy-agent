"""Ingest every .txt / .md file in a folder via POST /ingest.

For each file: read the text, give it a stable document_id (its "Document ID:" header
line if it has one, e.g. POL-101, otherwise based on its path), skip README files,
call /ingest, and print the chunk count. At the end, print the total number of
chunks in the vector store (from GET /health/pinecone).

Re-running is safe: the same file always gets the same document_id, so /ingest
replaces its old chunks instead of duplicating them.

Usage (from the project folder):
    .venv/bin/python scripts/ingest_docs.py path/to/northwind-docs
    .venv/bin/python scripts/ingest_docs.py path/to/northwind-docs --api https://YOUR-SERVICE.onrender.com

INGEST_TOKEN is read from your .env file (never pass it on the command line).
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

EXTENSIONS = {".txt", ".md"}


DOC_ID_LINE = re.compile(r"^\s*Document ID:\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*$", re.MULTILINE)


def stable_document_id(path: Path, root: Path, prefix: str, text: str = "") -> str:
    """Use the 'Document ID: POL-101' header line if the file has one, else a slug of its path.

    e.g. a file with 'Document ID: POL-101' -> POL-101
         northwind-docs/policies/Returns Policy.md -> northwind-policies-returns-policy
    """
    match = DOC_ID_LINE.search(text)
    if match:
        return match.group(1)
    rel = path.relative_to(root).with_suffix("")
    slug = re.sub(r"[^a-z0-9]+", "-", "-".join(rel.parts).lower()).strip("-")
    return f"{prefix}-{slug}" if prefix else slug


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="folder with the documents (searched recursively)")
    parser.add_argument("--api", default="http://localhost:8000", help="API base URL (default: local)")
    parser.add_argument("--prefix", default="northwind", help="prefix for every document_id")
    args = parser.parse_args()

    load_dotenv()
    token = os.getenv("INGEST_TOKEN")
    if not token:
        sys.exit("INGEST_TOKEN is not set in .env")
    if not args.folder.is_dir():
        sys.exit(f"Not a folder: {args.folder}")

    api = args.api.rstrip("/")
    # README files describe the corpus (and may contain the answers), so they are not ingested.
    files = sorted(
        p
        for p in args.folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.stem.lower().startswith("readme")
    )
    if not files:
        sys.exit(f"No .txt or .md files found in {args.folder}")

    print(f"Ingesting {len(files)} files into {api}\n")
    total_chunks, total_cost, failed = 0, 0.0, 0
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        doc_id = stable_document_id(path, args.folder, args.prefix, text)
        try:
            r = requests.post(
                f"{api}/ingest",
                json={"document_id": doc_id, "source": path.name, "text": text},
                headers={"X-Ingest-Token": token},
                timeout=120,
            )
        except requests.RequestException as e:
            print(f"  FAILED  {path.name}: {e}")
            failed += 1
            continue
        if r.ok:
            d = r.json()
            total_chunks += d["chunks_indexed"]
            total_cost += d["cost_usd"]
            print(f"  {d['chunks_indexed']:>3} chunks  {doc_id}  ({path.name})")
        else:
            print(f"  FAILED  {path.name}: HTTP {r.status_code} {r.text[:200]}")
            failed += 1

    print(f"\nIngested {total_chunks} chunks from {len(files) - failed} files (cost ${total_cost:.6f}).")
    if failed:
        print(f"{failed} file(s) failed, see above.")

    # Pinecone takes a few seconds to update its counts after an upsert.
    time.sleep(10)
    health = requests.get(f"{api}/health/pinecone", timeout=60).json()
    print(f"Total chunks in the vector store: {health.get('vector_count', '?')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
