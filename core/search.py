from __future__ import annotations

import re
from typing import Iterator, Sequence


WORDS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
STOP_WORDS = {"of", "in", "to", "is", "it", "the", "was", "and", "did", "on", "that", "this", "please"}


def _terms(text: str) -> Iterator[str]:
    for word in WORDS.findall(text.casefold()):
        if word.isascii():
            if len(word) > 1:
                yield word
        else:
            yield from (word[index:index + 2] for index in range(len(word) - 1))


def search_terms(text: str) -> set[str]:
    return {word for word in _terms(text) if word not in STOP_WORDS}


def history_keywords(history: Sequence[dict]) -> str:
    # Keep whole English words so substring searches also find e.g. "route" in "router".
    # Newlines separate terms to prevent matches spanning different words or messages.
    words = {word for message in history
             if message["role"] in ("user", "assistant") and message.get("content")
             for word in _terms(message["content"])}
    return "\n".join(sorted(words))
