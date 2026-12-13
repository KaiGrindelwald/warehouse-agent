"""Tokenisation and markdown chunking shared by BM25 and the hashing embedder."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?%?")
STOPWORDS = frozenset(
    "a an the and or of to in on for with by at from is are was were be been it its this that these those "
    "as how what which who whom when where why do does did can could should would will our we you your their "
    "they them there here than then into over per not no any all each if".split()
)


def _stem(t: str) -> str:
    """Light plural stemming: 'laptops' -> 'laptop', 'categories' -> 'category'."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")) and not t[-2].isdigit():
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # e.g. "returns_policy#return-window"
    doc_id: str        # file stem, e.g. "returns_policy"
    title: str         # document title (H1)
    section: str       # section heading (H2), "" for the intro
    text: str          # body text of the section

    @property
    def indexed_text(self) -> str:
        """Title and heading are prepended so a chunk is findable by its topic."""
        head = f"{self.title} - {self.section}" if self.section else self.title
        return f"{head}\n{self.text}"


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def chunk_markdown(doc_id: str, text: str) -> list[Chunk]:
    """One chunk per H2 section; the text before the first H2 becomes an intro chunk."""
    title, section, buf, chunks = doc_id, "", [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            cid = f"{doc_id}#{_slug(section) or 'intro'}"
            chunks.append(Chunk(cid, doc_id, title, section, body))

    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            section, buf = line[3:].strip(), []
        else:
            buf.append(line)
    flush()
    return chunks


def load_docs(folder: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
    return chunks
