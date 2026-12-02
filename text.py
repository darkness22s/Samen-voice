"""Character-level text front end. Tiny Voca reads characters directly, so there are no extra dependencies."""

PAD = "_"  # id 0, used for padding
CHARS = " abcdefghijklmnopqrstuvwxyz'.,!?-"
SYMBOLS = PAD + CHARS
SYMBOL_TO_ID = {c: i for i, c in enumerate(SYMBOLS)}


def normalize(text: str) -> str:
    """Lowercase, keep only symbols the model knows, and collapse whitespace."""
    kept = "".join(c for c in text.lower() if c in CHARS)
    return " ".join(kept.split())


def text_to_ids(text: str) -> list[int]:
    return [SYMBOL_TO_ID[c] for c in normalize(text)]
