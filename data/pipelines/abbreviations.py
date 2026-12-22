"""
Detects a paper's abbreviation definitions, e.g. "pentosan polysulfate sodium
(PPS)" -> {"PPS": "pentosan polysulfate sodium"}.

Implements the Schwartz & Hearst (2003) algorithm, the same one scispaCy's
AbbreviationDetector uses, without spaCy (whose numpy<2 requirement conflicts
with the embedding stack):

  1. Candidates: "long form (SHORT FORM)", where the parenthesized text looks
     like an abbreviation (2-10 chars, at most 2 words, contains a capital).
  2. Window: up to min(len(SF) + 5, 2 * len(SF)) words before the "(".
  3. Match the short form's letters right to left inside the window; its
     first letter must start a word. The long form starts there.

Maps are per paper: acronyms collide across papers (PPS = pentosan
polysulfate sodium, or post-polio syndrome). The first definition in a paper wins.

Usage (examples):
    python abbreviations.py
"""

import re

# "(SF)" or "(SF; ..." / "(SF, ...": the short form is the first part
_PAREN = re.compile(r"\(([^()]{1,40})\)")
_NOT_ACRONYM = re.compile(r"^(fig|figure|table|supplementary|see|e\.g|i\.e|ref|refs)\b", re.I)


def _short_form_candidate(inside: str):
    """The abbreviation candidate from a parenthesis' content, or None."""
    sf = re.split(r"[;,]", inside, maxsplit=1)[0].strip()
    if not 2 <= len(sf) <= 10 or len(sf.split()) > 2:
        return None
    if not sf[0].isalnum() or _NOT_ACRONYM.match(sf) or sf.replace(".", "").isdigit():
        return None
    # At least 2 capitals ("IC", "cDNA"), or 1 capital plus a digit/hyphen/slash
    # ("Nrf2", "IL-6"). Rejects capitalized words: (Sigma), (Wuhan), panel labels (Ci)
    uppers = sum(c.isupper() for c in sf)
    if uppers < 2 and not (uppers == 1 and any(c.isdigit() or c in "-/" for c in sf)):
        return None
    # Quantities, not abbreviations: (5 μM), (39 DEGs), (2H), (6S).
    # Real ones starting with a digit survive: 5-HT, 8-OHdG, 16S rRNA
    if re.match(r"^\d+\s", sf) or (len(sf) == 2 and sf[0].isdigit()):
        return None
    return sf


def _best_long_form(sf: str, window: str):
    """Schwartz & Hearst's matching: walk the short form right to left and find
    each letter in the window, also right to left. The first letter of the
    short form must be at the start of a word. Returns the long form or None."""
    s, l = len(sf) - 1, len(window) - 1
    while s >= 0:
        c = sf[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        # Move left until the letter matches; for the first letter, it must also start a word
        while l >= 0 and (window[l].lower() != c or (s == 0 and l > 0 and window[l - 1].isalnum())):
            l -= 1
        if l < 0:
            return None
        l -= 1
        s -= 1
    start = window.rfind(" ", 0, l + 1) + 1  # beginning of the word where matching ended
    return window[start:].strip()


def find_abbreviations(paragraphs: list) -> dict:
    """{short form: long form} for every definition found, first one wins."""
    found = {}
    for text in paragraphs:
        for match in _PAREN.finditer(text):
            sf = _short_form_candidate(match.group(1))
            if not sf or sf in found:
                continue
            # Window: words before "(" in the same sentence/clause
            before = re.split(r"(?<=[.;:!?])\s", text[:match.start()])[-1]
            words = before.split()
            max_words = min(len(sf) + 5, len(sf) * 2)
            window = " ".join(words[-max_words:])
            lf = _best_long_form(sf, window)
            if not lf:
                continue
            lf = lf.strip(" ,;:-\"'")  # stray punctuation and quote marks at the ends
            # Sanity checks: longer than the short form, not containing it, and not
            # starting inside another parenthesis ("(PI3K)-Akt-mammalian target…")
            if len(lf) > len(sf) and sf.lower() not in lf.lower().split() and not lf.startswith("("):
                found[sf] = lf
    return found


def in_text(abbreviations: dict, text: str) -> dict:
    """The subset of a paper's abbreviations that appear in this text."""
    return {sf: lf for sf, lf in abbreviations.items()
            if re.search(rf"(?<![\w-]){re.escape(sf)}(?![\w-])", text)}


if __name__ == "__main__":
    examples = [
        "Pentosan polysulfate sodium (PPS) is the only oral drug approved for IC.",
        "Patients with interstitial cystitis/bladder pain syndrome (IC/BPS) were enrolled.",
        "Intravesical dimethyl sulfoxide (DMSO) was instilled weekly.",
        "We injected botulinum toxin A (BoNT-A, 100 U) into the detrusor.",
        "Mean pain scores fell (n = 27) and were lower (p < 0.05) than baseline (Figure 1).",
    ]
    abbrevs = find_abbreviations(examples)
    for sf, lf in abbrevs.items():
        print(f"  {sf:8} = {lf}")
    print("in 'PPS was given; DMSO was not':", in_text(abbrevs, "PPS was given; DMSO was not"))
