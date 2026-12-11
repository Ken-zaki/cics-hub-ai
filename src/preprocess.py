import re


_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_NON_WORD_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize(text: str) -> list[str]:
    """Lowercase, remove URLs/punctuation, collapse whitespace, and drop 1-char tokens.

    Keep this sequence and its ASCII character rule identical to the Dart
    implementation; no stemming or stop-word removal is performed.
    """
    text = _URL_PATTERN.sub(" ", text.lower())
    text = _NON_WORD_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return [token for token in text.split(" ") if len(token) >= 2]
