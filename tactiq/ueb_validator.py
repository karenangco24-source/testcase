"""
ueb_validator.py - an INDEPENDENT second opinion.

It does not import the tables, decoder or parser. It re-checks the raw cells
against the final text using its own small constants, so a bug in the parser
can't hide itself here.
"""

CAP, NUM, LETTER_SIGN = "6", "3456", "56"
DIGIT_CELLS = {"1", "12", "14", "145", "15", "124", "1245", "125", "24", "245"}
CANNOT_START_WORD = {"346", "2", "235", "2356"}   # ing, ea, ff, gg


def _canon(cell):
    if cell is None:
        return ""
    if isinstance(cell, (list, tuple)):
        if len(cell) == 6 and all(v in (0, 1) for v in cell):
            return "".join(str(i + 1) for i, v in enumerate(cell) if v)
        cell = "".join(str(d) for d in cell)
    return "".join(sorted({c for c in str(cell) if c in "123456"}))


def _words(cells):
    words, cur = [], []
    for c in map(_canon, cells):
        if c:
            cur.append(c)
        elif cur:
            words.append(cur); cur = []
    if cur:
        words.append(cur)
    return words


def check_word(n, cells, out):
    problems, body, caps = [], list(cells), None
    tag = f"word {n}"
    if body[:2] == [CAP, CAP]:
        caps, body = "word", body[2:]
    elif body[:1] == [CAP]:
        caps, body = "letter", body[1:]
    if caps and not body:
        problems.append(f"{tag}: capital indicator with nothing to capitalise")
    if body[:1] == [LETTER_SIGN]:
        body = body[1:]
        if not body:
            problems.append(f"{tag}: letter sign with nothing after it")

    letters = [ch for ch in out if ch.isalpha()]
    if body[:1] == [NUM]:
        if len(body) == 1 or body[1] not in DIGIT_CELLS:
            problems.append(f"{tag}: number sign not followed by a digit cell")
        if letters:
            problems.append(f"{tag}: number contains letters: {out!r}")
        return problems

    if len(body) > 1 and body[0] in CANNOT_START_WORD:
        problems.append(f"{tag}: cell {body[0]} cannot begin a longer word")
    if caps == "word" and letters and not all(ch.isupper() for ch in letters):
        problems.append(f"{tag}: capital-word indicator but output is {out!r}")
    if caps == "letter" and letters and not letters[0].isupper():
        problems.append(f"{tag}: capital indicator but first letter is lowercase in {out!r}")
    if not caps and any(ch.isupper() for ch in letters):
        problems.append(f"{tag}: capitals in output without a capital indicator")
    return problems


def validate(cells, text):
    """Return a list of problems; an empty list means all checks passed."""
    words_in = _words(cells)
    words_out = text.split(" ") if text else []
    problems = []
    if len(words_in) != len(words_out):
        problems.append(f"word count mismatch: {len(words_in)} cell-words vs {len(words_out)} text-words")
    if "[?]" in text:
        problems.append("some cells could not be decoded ([?] in output)")
    for i, w in enumerate(words_in):
        out = words_out[i] if i < len(words_out) else ""
        problems += check_word(i + 1, w, out)
    return problems
