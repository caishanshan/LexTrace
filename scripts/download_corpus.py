"""Download official public legal texts and normalize them to UTF-8 TXT.

Usage: python scripts/download_corpus.py
"""
from __future__ import annotations

import html
import io
import json
import os
import re
import ssl
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "corpus" / "sources.json"
RAW = ROOT / "data" / "corpus" / "raw"
TEXT = ROOT / "data" / "corpus" / "txt"


class TextExtractor(HTMLParser):
    SKIP = frozenset({"script", "style", "noscript", "svg"})

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in self.SKIP:
            self.skip += 1
        elif tag.lower() in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag.lower() in self.SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def normalize_html(content: bytes) -> str:
    parser = TextExtractor()
    parser.feed(content.decode("utf-8", errors="ignore"))
    text = html.unescape("".join(parser.parts))
    text = text.replace("\xa0", " ").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "traceable-rag-corpus/0.1"})
    context = ssl._create_unverified_context() if os.getenv("CORPUS_INSECURE_TLS") == "1" else None
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        return response.read()


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    RAW.mkdir(parents=True, exist_ok=True)
    TEXT.mkdir(parents=True, exist_ok=True)
    report = []
    for item in manifest:
        raw_path = RAW / f"{item['id']}.{item['format']}"
        txt_path = TEXT / f"{item['id']}.txt"
        print(f"downloading {item['title']} ...", flush=True)
        try:
            content = download(item["url"])
            raw_path.write_bytes(content)
            if item["format"] == "html":
                text = normalize_html(content)
            else:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(content))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            txt_path.write_text(text, encoding="utf-8")
            report.append({**item, "status": "ok", "bytes": len(content), "chars": len(text)})
            print(f"  {len(text):,} chars", flush=True)
        except Exception as exc:  # noqa: BLE001 — keep downloading remaining corpus files
            report.append({**item, "status": "error", "error": str(exc)})
            print(f"  ERROR: {exc}", flush=True)
    (ROOT / "data" / "corpus" / "download-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    good = [item for item in report if item["status"] == "ok"]
    print(f"downloaded {len(good)}/{len(report)} documents, {sum(item['chars'] for item in good):,} chars")


if __name__ == "__main__":
    main()
