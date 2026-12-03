"""
ueb_tables.py - UEB Grade 2 lookup tables (DATA ONLY, no logic).

A cell is written as a string of its raised dots in ascending order.
Dots 1-2-3 run down the left column, dots 4-5-6 down the right column,
so the letter h (dots 1, 2, 5) has the key "125".

Many different meanings share the same dots (e.g. "2" is the comma OR the
groupsign "ea"). These tables list every meaning; picking the right one
from context is the job of ueb_parser.py.
"""

# ---- Grade 1 basics -------------------------------------------------------
LETTERS = {
    "1": "a", "12": "b", "14": "c", "145": "d", "15": "e", "124": "f",
    "1245": "g", "125": "h", "24": "i", "245": "j", "13": "k", "123": "l",
    "134": "m", "1345": "n", "135": "o", "1234": "p", "12345": "q",
    "1235": "r", "234": "s", "2345": "t", "136": "u", "1236": "v",
    "2456": "w", "1346": "x", "13456": "y", "1356": "z",
}

# After the number sign, the cells for a-j mean 1-9 and 0.
DIGITS = {
    "1": "1", "12": "2", "14": "3", "145": "4", "15": "5",
    "124": "6", "1245": "7", "125": "8", "24": "9", "245": "0",
}

# ---- Indicators -----------------------------------------------------------
CAPITAL = "6"          # once = next letter; twice = whole word
NUMBER = "3456"
LETTER_SIGN = "56"     # "this is a letter, not a wordsign / number"

# ---- Punctuation ----------------------------------------------------------
TRAILING_PUNCT = {"2": ",", "23": ";", "25": ":", "256": ".",
                  "235": "!", "236": "?", "356": "\u201d"}
LEADING_PUNCT = {"236": "\u201c"}
INTERNAL_PUNCT = {"3": "'", "36": "-"}

# ---- Wordsigns (only when the cell stands alone as a whole word) ----------
ALPHABETIC_WORDSIGNS = {
    "1": "a", "12": "but", "14": "can", "145": "do", "15": "every",
    "124": "from", "1245": "go", "125": "have", "245": "just",
    "13": "knowledge", "123": "like", "134": "more", "1345": "not",
    "1234": "people", "12345": "quite", "1235": "rather", "234": "so",
    "2345": "that", "136": "us", "1236": "very", "2456": "will",
    "1346": "it", "13456": "you", "1356": "as",
}
STRONG_WORDSIGNS = {
    "12346": "and", "123456": "for", "12356": "of", "2346": "the",
    "23456": "with", "16": "child", "146": "shall", "1456": "this",
    "156": "which", "1256": "out", "34": "still",
}
LOWER_WORDSIGNS = {
    "23": "be", "26": "enough", "35": "in", "236": "his",
    "356": "was", "2356": "were",
}

# ---- Groupsigns (inside words) -------------------------------------------
STRONG_GROUPSIGNS = {            # allowed almost anywhere in a word
    "12346": "and", "123456": "for", "12356": "of", "2346": "the",
    "23456": "with", "16": "ch", "126": "gh", "146": "sh", "1456": "th",
    "156": "wh", "1246": "ed", "12456": "er", "1256": "ou", "246": "ow",
    "34": "st", "345": "ar", "346": "ing",
}
NOT_AT_START = {"346"}           # "ing" may not begin a word

LOWER_GROUPSIGNS_MIDDLE = {      # only in the MIDDLE of a word
    "2": "ea", "23": "bb", "25": "cc", "235": "ff", "2356": "gg",
}
LOWER_GROUPSIGNS_ANYWHERE = {"26": "en", "35": "in"}
PREFIXES = {"23": "be", "25": "con", "256": "dis"}   # start of a longer word

# ---- Shortforms (whole word, spelled with plain letters) ------------------
SHORTFORMS = {
    "ab": "about", "abv": "above", "ac": "according", "acr": "across",
    "af": "after", "afn": "afternoon", "ag": "again", "agst": "against",
    "al": "also", "alm": "almost", "alr": "already", "alw": "always",
    "bl": "blind", "brl": "braille", "cd": "could", "chn": "children",
    "fr": "friend", "fst": "first", "gd": "good", "grt": "great",
    "hm": "him", "hmf": "himself", "lr": "letter", "ll": "little",
    "mch": "much", "mst": "must", "nec": "necessary", "qk": "quick",
    "rcv": "receive", "rjc": "rejoice", "sd": "said", "shd": "should",
    "sch": "such", "td": "today", "tgr": "together", "tm": "tomorrow",
    "tn": "tonight", "wd": "would", "yr": "your", "yrf": "yourself",
}

KNOWN_LIMITATIONS = [
    "Only a subset of UEB Grade 2 is supported (see tables above).",
    "Capital indicators are only read at the start of a word; capitals in the middle (e.g. McDonald) are not.",
    "Capital passage (three capital signs) is not supported.",
    "Numbers: digits, comma and decimal point only; a letter a-j right after a number is not supported.",
    "Wordsigns/shortforms are not applied to hyphenated or apostrophe words (well-known, can't).",
    "The decoder trusts the encoder's choice of contractions; it does not check syllable-boundary rules.",
    "Two-cell punctuation (brackets, dashes) and the 'to'/'into'/'by' joined wordsigns are not supported.",
]
