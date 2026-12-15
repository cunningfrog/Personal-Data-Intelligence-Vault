"""Sentence-aware chunking with character overlap.

Chunks are packed from whole sentences up to `chunk_size` characters; the next chunk
starts with the trailing sentences of the previous one (up to `overlap` characters)
so an answer that straddles a boundary is still retrievable. Page numbers are kept
so answers can cite "file.pdf, p. 3".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.parsing import Page

# sentence end, blank line, or a line break before a heading / list item
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}|\n(?=\s*(?:#|[-*\u2022]\s|\d+[.)]\s))")
_WS = re.compile(r"[ \t\r\f\v]+")


@dataclass
class TextChunk:
    index: int
    page: int
    text: str


def normalise(text: str) -> str:
    text = text.replace("\x00", "")
    text = _WS.sub(" ", text)
    text = re.sub(r"^(#{1,6} [^\n]*)$", r"\1\n", text, flags=re.M)  # a heading ends its own sentence
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc", "no", "inc", "ltd",
    "co", "e.g", "i.e", "fig", "approx", "dept", "est", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "sept", "oct", "nov", "dec", "rs",
}


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation / blank lines, without breaking after 'Dr.', 'e.g.' etc."""
    raw = [" ".join(s.split()) for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]
    out: list[str] = []
    for piece in raw:
        if out:
            last_word = out[-1].rsplit(" ", 1)[-1].rstrip(".").lower()
            if out[-1].endswith(".") and (last_word in _ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha())):
                out[-1] = f"{out[-1]} {piece}"
                continue
        out.append(piece)
    return out


def _hard_wrap(sentence: str, size: int) -> list[str]:
    """Split a single over-long 'sentence' (tables, minified text) on word boundaries."""
    words, out, cur = sentence.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > size:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
        while len(cur) > size:  # a single enormous token
            out.append(cur[:size])
            cur = cur[size:]
    if cur:
        out.append(cur)
    return out


def chunk_pages(pages: list[Page], chunk_size: int = 800, overlap: int = 120) -> list[TextChunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Need chunk_size > overlap >= 0")

    chunks: list[TextChunk] = []
    for page in pages:
        sentences: list[str] = []
        for s in split_sentences(normalise(page.text)):
            sentences.extend(_hard_wrap(s, chunk_size) if len(s) > chunk_size else [s])

        window: list[str] = []
        length = 0
        for sentence in sentences:
            if window and length + 1 + len(sentence) > chunk_size:
                chunks.append(TextChunk(len(chunks), page.number, "\n".join(window)))
                # carry trailing sentences forward as overlap
                carry: list[str] = []
                carry_len = 0
                for prev in reversed(window):
                    if carry_len + len(prev) + 1 > overlap:
                        break
                    carry.insert(0, prev)
                    carry_len += len(prev) + 1
                window, length = carry, max(carry_len - 1, 0)
            window.append(sentence)
            length += len(sentence) + (1 if length else 0)
        if window:
            text = "\n".join(window)
            # skip a tail that is only overlap already present in the previous chunk
            if not (chunks and chunks[-1].page == page.number and chunks[-1].text.endswith(text)):
                chunks.append(TextChunk(len(chunks), page.number, text))
    return [c for c in chunks if c.text.strip()]
