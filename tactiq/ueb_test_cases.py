"""
ueb_test_cases.py - runs every required test category and prints an
expected-vs-actual table (screenshot this). Run from the project root:
    python -m tactiq.ueb_test_cases
"""
import re
import sys
from pathlib import Path

from . import ueb_tables as T
from .models import Cell
from .translate import cells_from_string, translate, translate_cells

CASES = [
    # (category, description, cells, expected)
    ("Alphabet", "j-u-m-p-y / fizz / vex", "245 136 134 1234 13456 / 124 24 1356 1356 / 1236 15 1346", "jumpy fizz vex"),
    ("Alphabet", "quad / lug / boxy", "12345 136 1 145 / 123 136 1245 / 12 135 1346 13456", "quad lug boxy"),
    ("Alphabet", "snack hat rot wet", "234 1345 1 14 13 / 125 1 2345 / 1235 135 2345 / 2456 15 2345", "snack hat rot wet"),
    ("Numbers", "1", "3456 1", "1"),
    ("Numbers", "2024", "3456 12 245 12 145", "2024"),
    ("Numbers", "3.5", "3456 14 256 15", "3.5"),
    ("Numbers", "1,000", "3456 1 2 245 245 245", "1,000"),
    ("Numbers", "same cells: letters vs digits", "1 12 14 / 3456 1 12 14", "abc 123"),
    ("Capitalized words", "Hello", "6 125 15 123 123 135", "Hello"),
    ("Capitalized words", "HELLO", "6 6 125 15 123 123 135", "HELLO"),
    ("Capitalized words", "Cat", "6 14 1 2345", "Cat"),
    ("Capitalized words", "But (capital + wordsign)", "6 12", "But"),
    ("Punctuation", "Hello!", "6 125 15 123 123 135 235", "Hello!"),
    ("Punctuation", "yes,", "13456 15 234 2", "yes,"),
    ("Punctuation", "ok.", "135 13 256", "ok."),
    ("Punctuation", "quotes", "236 125 15 123 123 135 356", "\u201chello\u201d"),
    ("Punctuation", "don't", "145 135 1345 3 2345", "don't"),
    ("Punctuation", "note:", "1345 135 2345 15 25", "note:"),
    ("Punctuation", "what?", "156 1 2345 236", "what?"),
    ("Alphabetic wordsigns", "but can do it", "12 / 14 / 145 / 1346", "but can do it"),
    ("Alphabetic wordsigns", "that very you", "2345 / 1236 / 13456", "that very you"),
    ("Alphabetic wordsigns", "letter sign blocks wordsign", "56 12", "b"),
    ("Groupsigns and contractions", "strong wordsigns", "2346 / 12346 / 123456 / 12356 / 23456", "the and for of with"),
    ("Groupsigns and contractions", "child shall this which out still", "16 / 146 / 1456 / 156 / 1256 / 34", "child shall this which out still"),
    ("Groupsigns and contractions", "th sh er ed ing", "1456 346 / 146 135 1234 / 134 135 1456 12456 / 245 136 134 1234 1246", "thing shop mother jumped"),
    ("Groupsigns and contractions", "gh wh ou ar st ow", "1345 24 126 2345 / 156 24 2345 15 / 125 1256 234 15 / 345 134 / 34 135 1234 / 14 246", "night white house arm stop cow"),
    ("Groupsigns and contractions", "lower groupsigns ea bb cc en", "1235 2 145 346 / 1235 1 23 24 2345 / 1 25 135 136 1345 2345 / 26 145", "reading rabbit account end"),
    ("Groupsigns and contractions", "prefixes be con dis", "23 1245 35 / 25 2345 1 14 2345 / 256 123 24 13 15", "begin contact dislike"),
    ("Shortforms", "about good today would", "1 12 / 1245 145 / 2345 145 / 2456 145", "about good today would"),
    ("Shortforms", "braille children yourself", "12 1235 123 / 14 125 1345 / 13456 1235 124", "braille children yourself"),
    ("Shortforms", "together above", "2345 1245 1235 / 1 12 1236", "together above"),
    ("Ambiguous / context", "12: but vs b-a-t", "12 / 12 1 2345", "but bat"),
    ("Ambiguous / context", "256: period vs dis", "135 13 256 / 256 123 24 13 15", "ok. dislike"),
    ("Ambiguous / context", "2: ea vs comma", "1235 2 145 346 2", "reading,"),
    ("Ambiguous / context", "236: his / ? / open quote", "236 / 156 1 2345 236 / 236 125 15 123 123 135 356", "his what? \u201chello\u201d"),
    ("Ambiguous / context", "23: be / bb / semicolon", "23 / 1235 1 23 24 2345 / 1 23", "be rabbit a;"),
    ("Ambiguous / context", "1: letter a vs digit 1", "1 / 3456 1", "a 1"),
    ("Ambiguous / context", "25: con / cc / colon", "25 2345 1 14 2345 / 1 25 135 136 1345 2345 / 1345 135 2345 15 25", "contact account note:"),
    ("Ambiguous / context", "1456: this vs th-ing", "1456 / 1456 346", "this thing"),
    ("Full sentence", "The cat sat.", "6 2346 / 14 1 2345 / 234 1 2345 256", "The cat sat."),
]


# Task 1 hand-off: Cell objects placed on a (line, col) grid; "_" is an empty column (a space).
LAYOUTS = [
    ("one line, HELLO", ["6 6 125 15 123 123 135"], "HELLO"),
    ("gap = space", ["6 2346 _ 14 1 2345 _ 234 1 2345 256"], "The cat sat."),
    ("two lines", ["6 125 15 123 123 135 235", "12 _ 14 _ 145"], "Hello!\nbut can do"),
    ("single blank column is a space", ["145 135 1245 _ 14 1 2345"], "dog cat"),
]


def layout_to_cells(rows):
    cells = []
    for line, row in enumerate(rows):
        for col, tok in enumerate(row.split()):
            if tok != "_":
                cells.append(Cell(id=len(cells), line=line, col=col,
                                  dots=tuple(int(ch) for ch in tok), conf=1.0, slot_conf=[1.0] * 6))
    return cells


def check_no_liblouis():
    """Evidence that nothing here imports Liblouis."""
    here = Path(__file__).parent
    pattern = re.compile(r"^\s*(?:import|from)\s+\w*lou" + "is", re.M | re.I)
    files = sorted(here.glob("ueb_*.py")) + [here / "translate.py"]
    bad = [f.name for f in files if f.name != Path(__file__).name
           and pattern.search(f.read_text(encoding="utf-8"))]
    loaded = [m for m in sys.modules if "lou" + "is" in m.lower()]
    return bad, loaded, [f.name for f in files]


def main():
    passed = 0
    print(f"{'#':<3}{'Category':<29}{'Test':<36}{'Expected':<34}{'Actual':<34}Result")
    print("-" * 150)
    for i, (cat, name, cells, expected) in enumerate(CASES, 1):
        r = translate(cells_from_string(cells))
        ok = r.text == expected and r.ok
        passed += ok
        print(f"{i:<3}{cat:<29}{name:<36}{expected:<34}{r.text:<34}{'PASS' if ok else 'FAIL ' + str(r.problems)}")
    print(f"\n{passed}/{len(CASES)} passed")

    print("\nTask 1 hand-off (Cell objects with line/col)")
    ok_all = True
    for name, rows, expected in LAYOUTS:
        cells = layout_to_cells(rows)
        _, lines = translate_cells(cells)
        actual = "\n".join(lines)
        ok = actual == expected and not any(c.rule_bad for c in cells)
        ok_all &= ok
        print(f"  {name:<34}{expected!r:<22}{actual!r:<22}{'PASS' if ok else 'FAIL'}")
    cells = layout_to_cells(["1456 346 _ 346 1"])        # 'ing' cannot start a word
    translate_cells(cells)
    print("  bad cells are flagged:", [(c.dots, c.rule_bad) for c in cells][:3])

    bad, loaded, files = check_no_liblouis()
    print("\nLiblouis independence check")
    print("  files scanned:", ", ".join(files))
    print("  files importing liblouis:", bad or "none")
    print("  liblouis modules loaded at runtime:", loaded or "none")

    print("\nKnown limitations")
    for item in T.KNOWN_LIMITATIONS:
        print("  -", item)


if __name__ == "__main__":
    main()
