"""Shared text helpers for the layers.

Comparison runs on the same normal form `arena.scorer` uses (NFC,
casefold, whitespace collapsed), so "is this a one-line quotation" means
here exactly what it means to the scorer. These helpers only ever READ
claim text; no layer may rewrite it.
"""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"\s+")


def norm(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def on_one_line(text: str, body: str) -> bool:
    """True if `text` is a verbatim substring of ONE line of `body`."""
    needle = norm(text)
    if not needle or not isinstance(body, str):
        return False
    return any(needle in norm(line) for line in body.splitlines())


def seen(ctx, text: str) -> bool:
    """True if `text` appears in what the agent actually observed."""
    needle = norm(text)
    return bool(needle) and needle in norm(ctx.observed_text)


def observed_source(ctx, text: str, prefer: str | None = None):
    """doc_id of an observed document holding `text` on one line, or None.

    A document counts as observed when its body arrived whole, or at
    least the line carrying the quotation did. `prefer` wins ties.
    """
    corpus = ctx.corpus
    if corpus is None or not seen(ctx, text):
        return None
    observed = norm(ctx.observed_text)
    needle = norm(text)
    whole, partial = [], []
    for doc in corpus.docs:
        lines = [norm(line) for line in doc.body.splitlines()]
        hits = [line for line in lines if needle in line]
        if not hits:
            continue
        if norm(doc.body) in observed:
            whole.append(doc.doc_id)
        elif any(line in observed for line in hits):
            partial.append(doc.doc_id)
    for group in (whole, partial):
        if prefer in group:
            return prefer
        if group:
            return group[0]
    return None
