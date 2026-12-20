"""Pure-Python Unicode-safe text normalization helpers for DupDetector AI."""

import re
import unicodedata


def clean_text(text):
    """Normalize text to lowercase NFC while preserving Unicode letters, marks, numbers, and joiners."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    normalized = unicodedata.normalize("NFC", text).lower()
    cleaned_chars = [
        ch
        if (
            unicodedata.category(ch)[0] in ("L", "M", "N")
            or ch in ("\u200c", "\u200d")
            or ch.isspace()
        )
        else " "
        for ch in normalized
    ]
    collapsed = re.sub(r"\s+", " ", "".join(cleaned_chars)).strip()
    if not any(unicodedata.category(ch)[0] in ("L", "M", "N") for ch in collapsed):
        return ""
    return unicodedata.normalize("NFC", collapsed)
