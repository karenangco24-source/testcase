"""
ueb_decoder.py - looks at ONE cell and lists everything it could mean.

It deliberately does not decide. "2" could be a comma or "ea"; choosing is
the parser's job because it needs the cell's position in the word.
"""
from dataclasses import dataclass

from . import ueb_tables as T


@dataclass(frozen=True)
class Meaning:
    kind: str   # e.g. "letter", "strong_group", "trailing_punct"
    text: str


def normalize_cell(cell):
    """Turn whatever Task 1 gives us into a canonical dot string like '125'.
    Returns '' for a blank cell (a space between words).

    Accepted: "125", "1-2-5", [1, 2, 5], or a 6-item 0/1 list [1,1,0,0,1,0].
    """
    if cell is None:
        return ""
    if isinstance(cell, (list, tuple)):
        if len(cell) == 6 and all(v in (0, 1) for v in cell):
            return "".join(str(i + 1) for i, v in enumerate(cell) if v)
        text = "".join(str(d) for d in cell)
    else:
        text = str(cell)
    return "".join(sorted({ch for ch in text if ch in "123456"}))


def candidates(dots):
    """Every possible meaning of this cell, ignoring context."""
    found = []

    def add(kind, table):
        if dots in table:
            found.append(Meaning(kind, table[dots]))

    add("letter", T.LETTERS)
    add("alphabetic_wordsign", T.ALPHABETIC_WORDSIGNS)
    add("strong_wordsign", T.STRONG_WORDSIGNS)
    add("lower_wordsign", T.LOWER_WORDSIGNS)
    add("prefix", T.PREFIXES)
    add("strong_group", T.STRONG_GROUPSIGNS)
    add("lower_group_any", T.LOWER_GROUPSIGNS_ANYWHERE)
    add("lower_group_middle", T.LOWER_GROUPSIGNS_MIDDLE)
    add("leading_punct", T.LEADING_PUNCT)
    add("trailing_punct", T.TRAILING_PUNCT)
    add("internal_punct", T.INTERNAL_PUNCT)
    if dots == T.CAPITAL:
        found.append(Meaning("capital_indicator", ""))
    if dots == T.NUMBER:
        found.append(Meaning("number_indicator", ""))
    if dots == T.LETTER_SIGN:
        found.append(Meaning("letter_indicator", ""))
    return found


def describe(dots):
    """Human-readable list of meanings (handy for 'detected pattern' screenshots)."""
    opts = [f"{m.kind}:{m.text!r}" if m.text else m.kind for m in candidates(dots)]
    return f"dots {dots or '(blank)'} -> " + (", ".join(opts) if opts else "no meaning")
