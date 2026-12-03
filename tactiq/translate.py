"""
translate.py - independent UEB Grade 2 translator (NO Liblouis).

Two ways in:

  translate_cells(cells)   Task 1 hand-off. Takes the Cell objects from build_cells()
                           (each has .line, .col, .dots), finds the words from the
                           column gaps, and fills in Cell.word / .text / .word_text /
                           .rule_bad / .rule_note. Returns (words, lines).
  translate_page(page)     Same, but for a whole PageResult (also sets .words, .lines).
  translate(flat_cells)    Plain list of cells, blank/None = space. Used by the tests.
"""
import json
import os
import sys
from dataclasses import dataclass, field

from .config import UEB
from .models import Cell, Word
from .ueb_decoder import normalize_cell
from .ueb_parser import UNKNOWN, parse, parse_word
from .ueb_validator import check_word, validate


# ---------------------------------------------------------------- Task 1 hand-off
def group_words(cells, gap=None):
    """Split Task 1 cells into lines, then words. Returns [(line_no, [[Cell,...], ...]), ...].
    Task 1 only builds cells that contain dots, so a blank cell shows up as a jump in .col."""
    gap = gap or UEB.word_gap_cols
    by_line = {}
    for c in cells:
        by_line.setdefault(c.line, []).append(c)
    out = []
    for ln in sorted(by_line):
        row = sorted(by_line[ln], key=lambda c: c.col)
        words, cur = [], [row[0]]
        for prev, c in zip(row, row[1:]):
            if c.col - prev.col >= gap:
                words.append(cur)
                cur = []
            cur.append(c)
        words.append(cur)
        out.append((ln, words))
    return out


def translate_cells(cells, gap=None):
    """Translate Task 1 cells in place. Returns (words, lines)."""
    words, lines, wid = [], [], 0
    for ln, line_words in group_words(cells, gap):
        texts = []
        for group in line_words:
            dots = [normalize_cell(c.dots) for c in group]
            r = parse_word(dots)
            problems = check_word(wid + 1, dots, r.text)       # independent second opinion
            note = "; ".join(problems)
            words.append(Word(id=wid, line=ln, cell_ids=[c.id for c in group], text=r.text,
                              valid=not problems and r.unknown == 0, note=note))
            for c, t, rule in zip(group, r.cell_text, r.cell_rule):
                c.word, c.text, c.word_text = wid, t, r.text
                c.rule_bad = bool(problems) or t == UNKNOWN
                c.rule_note = note if problems else (rule if t == UNKNOWN else "")
            texts.append(r.text)
            wid += 1
        lines.append(" ".join(texts))
    return words, lines


def translate_page(page, gap=None):
    """Fill a PageResult from Task 1 (page.cells) with the translation."""
    page.words, page.lines = translate_cells(page.cells, gap)
    return page


def cells_from_json(path):
    """Load the cells.json that Task 1 writes, as Cell objects."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Cell(id=c["id"], line=c["line"], col=c["col"], dots=tuple(c["dots"]),
                 conf=c.get("confidence", 1.0), slot_conf=c.get("slot_confidence", []))
            for c in data["cells"]]


def save_translation(out_dir, cells, words, lines):
    """Write translation.txt (the text) and translation.json (word + cell detail)."""
    with open(os.path.join(out_dir, "translation.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    by_id = {c.id: c for c in cells}
    detail = {
        "text": "\n".join(lines),
        "words": [{"id": w.id, "line": w.line, "text": w.text, "valid": w.valid, "note": w.note,
                   "cells": [{"id": i, "dots": list(by_id[i].dots), "text": by_id[i].text,
                              "rule_bad": by_id[i].rule_bad, "rule_note": by_id[i].rule_note}
                             for i in w.cell_ids]} for w in words],
    }
    with open(os.path.join(out_dir, "translation.json"), "w", encoding="utf-8") as f:
        json.dump(detail, f, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- flat API (tests)
@dataclass
class Translation:
    text: str
    words: list = field(default_factory=list)      # per-word trace
    problems: list = field(default_factory=list)   # validator output

    @property
    def ok(self):
        return not self.problems


def translate(cells):
    """cells: dot strings / lists, with None or '' meaning a space between words."""
    words = parse(cells)
    text = " ".join(w.text for w in words)
    return Translation(text=text, words=words, problems=validate(cells, text))


def cells_from_string(s):
    """Test helper: '6 125 15 / 14 1' -> cells, where '/' is a word gap.
    Write each cell separately (a double capital sign is '6 6', not '66')."""
    return [None if tok == "/" else tok for tok in s.split()]


def print_trace(result):
    for w in result.words:
        print(f"  word -> {w.text!r}")
        for s in w.steps:
            print(f"      {s.dots:>8}  ->  {s.text!r:<10} {s.rule}")


def _main(argv):
    if len(argv) > 1:                                    # python -m tactiq.translate path/to/cells.json
        cells = cells_from_json(argv[1])
        words, lines = translate_cells(cells)
        print("\n".join(lines))
        bad = [w for w in words if not w.valid]
        print(f"\n{len(words)} words, {len(bad)} flagged by the rule checks")
        for w in bad:
            print(f"  word {w.id} (line {w.line}) {w.text!r}: {w.note or 'undecodable cell'}")
        return
    r = translate(cells_from_string("6 6 125 15 123 123 135"))   # the HELLO example
    print("Translated text:", r.text)
    print_trace(r)
    print("Validator:", "all checks passed" if r.ok else r.problems)


if __name__ == "__main__":
    _main(sys.argv)
