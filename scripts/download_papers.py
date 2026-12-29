"""Download the demo corpus: 12 arXiv papers about retrieval and RAG.

The PDFs come from the public arXiv bucket on Google Cloud Storage. They are not stored
in this repository because the authors hold the copyright.
"""

import json
import sys
from pathlib import Path

import httpx2

BASE = "https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf"


def main() -> None:
    papers = json.loads(Path("eval/papers.json").read_text())
    target = Path("data/papers")
    target.mkdir(parents=True, exist_ok=True)
    for name in papers:
        path = target / name
        if path.exists():
            continue
        response = httpx2.get(f"{BASE}/{name[:4]}/{name}", timeout=60)
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            sys.exit(f"{name}: the server did not return a PDF")
        path.write_bytes(response.content)
        print(f"downloaded {papers[name]}")


if __name__ == "__main__":
    main()
