"""
ueb_parser.py - decides what each cell MEANS, using context.

Order of decisions for one word (cells between two blanks):
  1. indicators (capital word / capital letter / letter sign)
  2. peel off punctuation at the edges
  3. number mode (after the number sign)
  4. whole-word rules (wordsigns, shortforms) - only if the word stands alone
  5. cell-by-cell rules using position: start / middle / end

Every decision is recorded as a Step that remembers WHICH cells of the word it
explains, so the result can be written back onto the Task 1 Cell objects.
"""
from dataclasses import dataclass, field

from . import ueb_tables as T
from .ueb_decoder import candidates, normalize_cell

UNKNOWN = "[?]"


@dataclass
class Step:
    dots: str
    text: str
    rule: str
    idx: tuple = ()          # positions (inside the word) of the cells this step explains


@dataclass
class WordResult:
    text: str = ""
    steps: list = field(default_factory=list)
    unknown: int = 0
    cell_text: list = field(default_factory=list)   # one entry per input cell
    cell_rule: list = field(default_factory=list)


def split_words(cells):
    """Group flat cells into words; a blank cell ends a word."""
    words, current = [], []
    for cell in cells:
        dots = normalize_cell(cell)
        if dots == "":
            if current:
                words.append(current)
                current = []
        else:
            current.append(dots)
    if current:
        words.append(current)
    return words


def _plain_letters(dots):
    if all(c in T.LETTERS for c in dots):
        return "".join(T.LETTERS[c] for c in dots)
    return None


def _whole_word(seg):
    """Rules that apply only when this IS the entire word. seg = [(idx, dots), ...]"""
    dots = [d for _, d in seg]
    if len(dots) == 1:
        for label, table in (("alphabetic wordsign", T.ALPHABETIC_WORDSIGNS),
                             ("strong wordsign", T.STRONG_WORDSIGNS),
                             ("lower wordsign", T.LOWER_WORDSIGNS)):
            if dots[0] in table:
                return table[dots[0]], label
        return None
    plain = _plain_letters(dots)
    if plain in T.SHORTFORMS:
        return T.SHORTFORMS[plain], "shortform"
    return None


def _position(i, n):
    if n == 1:
        return "alone"
    return "start" if i == 0 else "end" if i == n - 1 else "middle"


def _choose_in_word(dots, i, n):
    """Pick ONE meaning for a cell inside a word, based on its position."""
    for m in candidates(dots):
        if m.kind == "prefix" and i == 0 and n > 1:
            return m
        if m.kind == "strong_group" and not (i == 0 and dots in T.NOT_AT_START):
            return m
        if m.kind == "lower_group_any":
            return m
        if m.kind == "lower_group_middle" and 0 < i < n - 1:
            return m
        if m.kind == "letter":
            return m
    return None


def _decode_segment(seg, res):
    n, out = len(seg), []
    for i, (idx, dots) in enumerate(seg):
        m = _choose_in_word(dots, i, n)
        if m is None:
            res.unknown += 1
            res.steps.append(Step(dots, UNKNOWN, f"no valid meaning at {_position(i, n)}", (idx,)))
            out.append(UNKNOWN)
        else:
            res.steps.append(Step(dots, m.text, f"{m.kind} ({_position(i, n)})", (idx,)))
            out.append(m.text)
    return "".join(out)


def _decode_number(cells, res):
    out, n = [], len(cells)
    for i, (idx, dots) in enumerate(cells):
        if dots in T.DIGITS:
            out.append(T.DIGITS[dots])
            res.steps.append(Step(dots, T.DIGITS[dots], "digit (number mode)", (idx,)))
        elif dots == "2" and 0 < i < n - 1:
            out.append(",")
            res.steps.append(Step(dots, ",", "comma inside number", (idx,)))
        elif dots == "256" and 0 < i < n - 1:
            out.append(".")
            res.steps.append(Step(dots, ".", "decimal point", (idx,)))
        else:
            res.unknown += 1
            out.append(UNKNOWN)
            res.steps.append(Step(dots, UNKNOWN, "not valid inside a number", (idx,)))
    return "".join(out)


def parse_word(dots):
    """dots: list of canonical dot strings for ONE word. Returns a WordResult."""
    res = WordResult()
    rest = list(enumerate(dots))                   # [(position in word, dots), ...]

    # 1. indicators
    caps = None
    if len(rest) > 2 and rest[0][1] == T.CAPITAL and rest[1][1] == T.CAPITAL:
        res.steps.append(Step("6 6", "", "capital word indicator", (rest[0][0], rest[1][0])))
        caps, rest = "word", rest[2:]
    elif len(rest) > 1 and rest[0][1] == T.CAPITAL:
        res.steps.append(Step("6", "", "capital letter indicator", (rest[0][0],)))
        caps, rest = "letter", rest[1:]
    force_letters = False
    if len(rest) > 1 and rest[0][1] == T.LETTER_SIGN:
        res.steps.append(Step("56", "", "letter sign (blocks wordsign reading)", (rest[0][0],)))
        force_letters, rest = True, rest[1:]

    # 2. edge punctuation (never peel the last remaining cell)
    leading, trailing = "", []
    if len(rest) > 1 and rest[0][1] in T.LEADING_PUNCT:
        leading = T.LEADING_PUNCT[rest[0][1]]
        res.steps.append(Step(rest[0][1], leading, "opening punctuation (start of word)", (rest[0][0],)))
        rest = rest[1:]
    while len(rest) > 1 and rest[-1][1] in T.TRAILING_PUNCT:
        mark = T.TRAILING_PUNCT[rest[-1][1]]
        res.steps.append(Step(rest[-1][1], mark, "punctuation (end of word)", (rest[-1][0],)))
        trailing.append(mark)
        rest = rest[:-1]

    # 3 / 4 / 5. the core of the word
    if len(rest) > 1 and rest[0][1] == T.NUMBER:
        res.steps.append(Step(T.NUMBER, "", "number sign", (rest[0][0],)))
        core = _decode_number(rest[1:], res)
    else:
        parts, seg = [], []
        for idx, c in rest:                        # split at apostrophe / hyphen
            if c in T.INTERNAL_PUNCT:
                if seg:
                    parts.append(("seg", seg))
                    seg = []
                parts.append(("punct", T.INTERNAL_PUNCT[c]))
                res.steps.append(Step(c, T.INTERNAL_PUNCT[c], "apostrophe/hyphen inside word", (idx,)))
            else:
                seg.append((idx, c))
        if seg:
            parts.append(("seg", seg))

        core = None
        if not force_letters and len(parts) == 1 and parts[0][0] == "seg":
            only = parts[0][1]
            ids = tuple(i for i, _ in only)
            hit = _whole_word(only)
            if hit:
                core = hit[0]
                res.steps.append(Step(" ".join(d for _, d in only), core, f"{hit[1]} (stands alone)", ids))
            elif len(only) == 1 and only[0][1] in T.TRAILING_PUNCT:
                core = T.TRAILING_PUNCT[only[0][1]]
                res.steps.append(Step(only[0][1], core, "punctuation on its own", ids))
        if core is None:
            core = "".join(_decode_segment(v, res) if k == "seg" else v for k, v in parts)

        if caps == "word":
            core = core.upper()
        elif caps == "letter" and core:
            core = core[0].upper() + core[1:]

    res.text = leading + core + "".join(reversed(trailing))

    # write the decisions back per input cell
    res.cell_text = [""] * len(dots)
    res.cell_rule = ["not decoded"] * len(dots)
    for s in res.steps:
        for k, i in enumerate(s.idx):
            res.cell_text[i] = s.text if k == 0 else ""
            res.cell_rule[i] = s.rule
    if caps == "word" and res.cell_text:                 # show capitals on the cells too
        res.cell_text = [t.upper() for t in res.cell_text]
    elif caps == "letter":
        for i, t in enumerate(res.cell_text):
            if t and t != UNKNOWN and t.isalpha():
                res.cell_text[i] = t[0].upper() + t[1:]
                break
    return res


def parse(cells):
    return [parse_word(w) for w in split_words(cells)]
