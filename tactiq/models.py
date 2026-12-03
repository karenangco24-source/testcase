from dataclasses import dataclass, field
import numpy as np


@dataclass
class Cell:
    id: int
    line: int
    col: int
    dots: tuple                 
    conf: float                
    slot_conf: list             
    box: np.ndarray = None    
    center: tuple = (0.0, 0.0)
    slot_xy: list = field(default_factory=list)   # (x, y) of the 6 dot positions, slot 1..6
    word: int = -1
    text: str = ""             
    word_text: str = ""
    low_conf: bool = False
    rule_bad: bool = False
    rule_note: str = ""
    flagged: bool = False
    reasons: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)

    @property
    def unicode(self) -> str:
        return chr(0x2800 + sum(1 << (d - 1) for d in self.dots))


@dataclass
class Word:
    id: int
    line: int
    cell_ids: list
    text: str = ""
    valid: bool = True
    note: str = ""


@dataclass
class PageResult:
    image_path: str
    cells: list
    words: list
    lines: list                 
    grid: dict                  
    cfg_stamp: str = ""
    stats: dict = field(default_factory=dict)
    scale: float = 1.0

    @property
    def text(self) -> str:
        return "\n".join(self.lines)