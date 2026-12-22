"""
Character normalization for chunk text and, later, user queries.

Different characters with the same meaning ("pain–free", "pain‐free",
"pain-free") don't match in keyword search, so they are mapped to one form.
Apply normalize_text() to everything that gets indexed AND to every query,
or the two sides won't match.

An explicit table, not unicodedata.normalize("NFKC"): NFKC would also change
characters that carry meaning ("m²" -> "m2", "CO₂" -> "CO2", "™" -> "TM").
Kept as-is on purpose: ± ≥ ≤ ° × Greek letters (TNF-α, IL-1β), accented
letters, super/subscripts.
"""

import re

_CHAR_MAP = {
    # Hyphens, dashes and minus signs -> "-"
    "‐": "-",   # ‐ hyphen
    "‑": "-",   # ‑ non-breaking hyphen
    "‒": "-",   # ‒ figure dash
    "–": "-",   # – en dash ("2–4 weeks")
    "−": "-",   # − minus sign ("−5")
    "﹣": "-",   # ﹣ small hyphen-minus
    "－": "-",   # － fullwidth hyphen-minus
    "—": " - ", # — em dash, used as sentence punctuation
    # Curly and other quotes -> straight quotes
    "‘": "'",   # ‘
    "’": "'",   # ’ ("women’s")
    "‚": "'",   # ‚
    "′": "'",   # ′ prime (5′ ends of DNA)
    "“": '"',   # “
    "”": '"',   # ”
    "„": '"',   # „
    "″": '"',   # ″ double prime
    # Special spaces -> normal space
    " ": " ",   # no-break space
    " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", " ": " ", " ": " ",
    " ": " ",   # thin space ("5 mg")
    " ": " ",   # hair space
    " ": " ",   # narrow no-break space
    "　": " ",   # ideographic space
    # Invisible characters -> removed
    "​": "", "‌": "", "‍": "", "﻿": "",
    # Look-alikes with the same meaning
    "µ": "μ",  # µ micro sign -> μ Greek mu ("µg" vs "μg")
    "ﬁ": "fi", "ﬂ": "fl",  # ligatures
}
_TABLE = str.maketrans(_CHAR_MAP)


def normalize_text(text: str) -> str:
    """Map character variants to one form and collapse repeated spaces.
    Line breaks are kept, since paragraph boundaries matter for chunking."""
    if not text:
        return text
    text = text.translate(_TABLE)
    return re.sub(r"[ \t]+", " ", text).strip()


if __name__ == "__main__":
    for example in ["pain‐free for 2–4 weeks", "women’s “bladder”", "5 µg/mL", "TNF‑α ≥ 18 years, −5 °C"]:
        print(f"{example!r:40} -> {normalize_text(example)!r}")
