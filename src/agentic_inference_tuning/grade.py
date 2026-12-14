"""Check a model answer against the expected number."""

import re

# A number like 12, -3, 1,250 or 4.5
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_answer(text: str) -> str | None:
    """Return the last number after the last 'Answer:', or else the last number in the text."""
    marker = text.rfind("Answer:")
    part = text[marker:] if marker != -1 else text
    numbers = NUMBER.findall(part)
    if not numbers:
        return None
    return numbers[-1].replace(",", "").rstrip(".")


def is_correct(expected: str, text: str) -> bool:
    got = extract_answer(text)
    if got is None:
        return False
    try:
        return float(got) == float(expected)
    except ValueError:
        return False