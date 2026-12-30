"""table_cards.py: a table that a phone page cannot show becomes cards.

The primers' tables are written for the wide column of the site. An e-book page on a phone holds about fifty
characters of table text, and a reader application does not scroll a table sideways: the part that is wider than the
page is cut off. ``build_book.py`` therefore passes the book through this module in pandoc's JSON form
(``pandoc --to json``), before pandoc writes the EPUB:

* ``plan()`` estimates, from the text of the cells alone, how the automatic table layout of a browser shares a phone
  page between the columns, and answers ``"table"`` or ``"cards"``;
* ``to_cards()`` turns a table into one block per row: the first cell is the title of the card, and every other cell
  is a line "column heading: content";
* ``transform()`` walks a document and replaces every table that the plan sends to cards.

A table stays a table when it fits: the longest unbreakable word of every column has room, and no column becomes so
narrow that its longest cell needs more than a few lines. The site lays record tables out as cards too
(``tools/site/hooks.py``); its rule looks for a tall grid on a wide screen, this one for a page of 340 px.

Standard library only. ``tools/ci/tests/test_book_tables.py`` holds the rule.
"""
from __future__ import annotations

import re

# The page: a phone in portrait gives a book about 340 px. The table font of book.css is 0.8 em of a body of about
# 17 px, and an average lower-case letter of Georgia is half an em wide: 6.8 px, so fifty letters cross the page.
# Widths below are in such letters. A table is kept only when it fits in MARGIN of the page, because the reader may
# choose a wider font or a larger type size.
PAGE_CHARS = 50        # average letters of table text across the page
MARGIN = 0.9           # the share of the page that a table may plan with
COLUMN_OVERHEAD = 1.75 # letters that the padding (2 x 0.4 em) and the border of one column take
WIDE = 1.25            # a capital letter or a digit is about a quarter wider than the average letter
HEADER_BOLD = 1.1      # a header cell is bold
PROSE_WIDTH = 20       # a column narrower than this many characters ...
MAX_LINES = 5          # ... whose longest cell needs more lines than this reads badly: the table becomes cards
TITLE_CHARS = 80       # a first cell longer than this is a field of its card, not the title
SHORT_KEY = 4          # a first cell shorter than this ("1", "T0") gets its column heading in front: "Step 1"

EMPTY_ATTR = ["", [], []]
WRAPPERS = ("Emph", "Strong", "Underline", "Strikeout", "Superscript", "Subscript", "SmallCaps")
# a browser may break a line after a hyphen or a dash that a letter follows (not after a slash, to stay on the safe side)
BREAK_AFTER = re.compile(r"(?<=[-\u2013\u2014])(?=[^\W\d])")
BR = re.compile(r"<br\s*/?>", re.I)


# ------------------------------------------------------------------ how wide is a cell?

class _Width:
    """The width of a cell in characters: its longest line, and its longest run that cannot break."""

    def __init__(self) -> None:
        self.line = 0.0
        self.run = 0.0
        self.max_line = 0.0
        self.max_run = 0.0

    def _end_run(self) -> None:
        self.max_run = max(self.max_run, self.run)
        self.run = 0.0

    def text(self, s: str) -> None:
        for i, part in enumerate(BREAK_AFTER.split(s)):
            if i:
                self._end_run()
            n = sum(WIDE if ch.isupper() or ch.isdigit() else 1.0 for ch in part)
            self.line += n
            self.run += n

    def code(self, s: str) -> None:
        # book.css lets inline code break anywhere, so a code span holds no run together: one character of it stays
        # with what is before it, one with what follows
        self.line += len(s)
        if s:
            self.run += 1
            self._end_run()
            self.run = 1.0 if len(s) > 1 else 0.0

    def atom(self, n: float) -> None:
        self.line += n
        self.run += n

    def space(self) -> None:
        self._end_run()
        self.line += 1

    def newline(self) -> None:
        self._end_run()
        self.max_line = max(self.max_line, self.line)
        self.line = 0.0

    def done(self) -> tuple[float, float]:
        self.newline()
        return self.max_line, self.max_run


def math_chars(tex: str) -> int:
    """About how many characters wide a formula is when it is typeset: a command is one symbol."""
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mathsf|mathtt|operatorname)\s*\{([^{}]*)\}", r"\1", tex)
    s = re.sub(r"\\[A-Za-z]+", "x", s)
    s = re.sub(r"[{}^_\s\\]", "", s)
    return max(1, len(s))


def _walk_inlines(inlines: list, w: _Width) -> None:
    for x in inlines:
        t, c = x["t"], x.get("c")
        if t == "Str":
            w.text(c)
        elif t in ("Space", "SoftBreak"):
            w.space()
        elif t == "LineBreak":
            w.newline()
        elif t == "Code":
            w.code(c[1])
        elif t == "Math":
            w.atom(math_chars(c[1]))
        elif t == "RawInline":
            if BR.fullmatch(c[1].strip()):
                w.newline()
            elif "<img" in c[1]:
                w.atom(3)      # a formula image of the Kindle edition
        elif t in WRAPPERS:
            _walk_inlines(c, w)
        elif t in ("Quoted", "Cite", "Span"):
            _walk_inlines(c[1], w)
        elif t == "Link":
            _walk_inlines(c[1], w)
        elif t == "Image":
            w.atom(10)


def measure(blocks: list) -> tuple[float, float]:
    """(longest line, longest unbreakable run) of a cell's blocks, in characters."""
    w = _Width()
    for b in blocks:
        if b["t"] in ("Plain", "Para"):
            _walk_inlines(b["c"], w)
            w.newline()
        else:           # a pipe table has no other block in a cell; anything else is as wide as the page
            w.atom(PAGE_CHARS)
            w.newline()
    return w.done()


def text_of(blocks: list) -> str:
    """The plain text of a cell (code and formulas included), for lengths and for the tests."""
    out: list[str] = []

    def walk(inlines: list) -> None:
        for x in inlines:
            t, c = x["t"], x.get("c")
            if t == "Str":
                out.append(c)
            elif t in ("Space", "SoftBreak", "LineBreak"):
                out.append(" ")
            elif t in ("Code", "Math"):
                out.append(c[1])
            elif t in WRAPPERS:
                walk(c)
            elif t in ("Quoted", "Cite", "Span", "Link", "Image"):
                walk(c[1])
            elif t == "RawInline" and "<img" in c[1]:
                out.append("\ufffc")      # an image stands for content: the cell is not empty

    for b in blocks:
        if b["t"] in ("Plain", "Para"):
            walk(b["c"])
            out.append(" ")
        else:
            out.append("\ufffc ")
    return "".join(out).strip()


# ------------------------------------------------------------------ table or cards?

def plan(needs: list[tuple[float, float]]) -> str:
    """"table" or "cards" for a table whose columns need (longest line, longest unbreakable run) characters.

    The automatic table layout gives every column its unbreakable run first and shares the rest of the page in
    proportion to what each column still wants. The table becomes cards when the runs alone do not fit, or when a
    column ends up narrower than PROSE_WIDTH while its longest cell needs more than MAX_LINES lines there.
    """
    cols = len(needs)
    if cols < 2:
        return "table"
    room = PAGE_CHARS * MARGIN - COLUMN_OVERHEAD * cols
    lo = [max(1.0, run) for _, run in needs]
    hi = [max(line, low) for (line, _), low in zip(needs, lo)]
    if sum(lo) > room:
        return "cards"
    if sum(hi) <= room:
        return "table"
    share = (room - sum(lo)) / (sum(hi) - sum(lo))
    for low, high in zip(lo, hi):
        width = low + (high - low) * share
        if width < PROSE_WIDTH and high / width > MAX_LINES:
            return "cards"
    return "table"


def _rows(table: dict) -> tuple[list, list] | None:
    """(header cells, body rows) of a simple table, each cell as its blocks; None when the table is not simple."""
    _attr, _caption, _colspecs, head, bodies, foot = table["c"]
    head_rows = head[1]
    if len(head_rows) != 1 or foot[1]:
        return None
    rows = []
    for body in bodies:
        if body[2]:                     # head rows inside a body
            return None
        rows.extend(body[3])
    all_rows = [head_rows[0]] + rows
    for row in all_rows:
        for cell in row[1]:
            if cell[2] != 1 or cell[3] != 1:        # a row span or a column span
                return None
    cols = len(head_rows[0][1])
    if not rows or any(len(r[1]) != cols for r in rows):
        return None
    return [c[4] for c in head_rows[0][1]], [[c[4] for c in r[1]] for r in rows]


def column_needs(header: list, rows: list) -> list[tuple[float, float]]:
    needs = []
    for i, head_cell in enumerate(header):
        line, run = measure(head_cell)
        line, run = line * HEADER_BOLD, run * HEADER_BOLD
        for row in rows:
            cell_line, cell_run = measure(row[i])
            line, run = max(line, cell_line), max(run, cell_run)
        needs.append((line, run))
    return needs


def decide(table: dict) -> str:
    simple = _rows(table)
    if simple is None:
        return "table"
    return plan(column_needs(*simple))


# ------------------------------------------------------------------ the cards

def _inlines(blocks: list) -> list | None:
    """The inlines of a cell that is one paragraph, else None."""
    if len(blocks) == 1 and blocks[0]["t"] in ("Plain", "Para"):
        return blocks[0]["c"]
    return None


def _strong(inlines: list) -> dict:
    if len(inlines) == 1 and inlines[0]["t"] == "Strong":
        return inlines[0]
    return {"t": "Strong", "c": inlines}


def _label(header_cell: list) -> list:
    """The column heading as the lead of a field: bold, with a colon, in a span that book.css styles."""
    inlines = _inlines(header_cell)
    text = text_of(header_cell)
    if not inlines or not text:
        return []
    lead = list(inlines) if text[-1] in ":?" else list(inlines) + [{"t": "Str", "c": ":"}]
    return [{"t": "Span", "c": [["", ["card-label"], []], [_strong(lead)]]}, {"t": "Space"}]


def _field(header_cell: list, cell: list) -> list:
    lead = _label(header_cell)
    inlines = _inlines(cell)
    if inlines is not None:
        return [{"t": "Para", "c": lead + list(inlines)}]
    blocks = [{"t": "Para", "c": b["c"]} if b["t"] == "Plain" else b for b in cell]
    return ([{"t": "Para", "c": lead[:1]}] if lead else []) + blocks


def to_cards(table: dict) -> dict:
    """The table as a Div of cards, one per body row. Call only when decide() says "cards"."""
    header, rows = _rows(table)
    cards = []
    for row in rows:
        blocks: list = []
        for i, cell in enumerate(row):
            text = text_of(cell)
            if not text:
                continue
            inlines = _inlines(cell)
            if i == 0 and inlines is not None and len(text) <= TITLE_CHARS:
                title = list(inlines)
                head_inlines = _inlines(header[0])
                if len(text) < SHORT_KEY and head_inlines and text_of(header[0]):
                    title = list(head_inlines) + [{"t": "Space"}] + title
                blocks.append({"t": "Div", "c": [["", ["card-title"], []], [{"t": "Para", "c": [_strong(title)]}]]})
            else:
                blocks.extend(_field(header[i], cell))
        if blocks:
            cards.append({"t": "Div", "c": [["", ["card"], []], blocks]})
    return {"t": "Div", "c": [["", ["cards"], []], cards]}


def transform(blocks: list, stats: dict | None = None) -> list:
    """The blocks with every table that does not fit a phone page laid out as cards; counts go into stats."""
    stats = stats if stats is not None else {}
    out = []
    for b in blocks:
        t = b["t"]
        if t == "Table":
            stats["tables"] = stats.get("tables", 0) + 1
            if decide(b) == "cards":
                stats["cards"] = stats.get("cards", 0) + 1
                b = to_cards(b)
        elif t == "BlockQuote":
            b["c"] = transform(b["c"], stats)
        elif t in ("Div", "Figure"):
            b["c"][-1] = transform(b["c"][-1], stats)
        elif t == "BulletList":
            b["c"] = [transform(item, stats) for item in b["c"]]
        elif t == "OrderedList":
            b["c"][1] = [transform(item, stats) for item in b["c"][1]]
        elif t == "DefinitionList":
            b["c"] = [[term, [transform(d, stats) for d in defs]] for term, defs in b["c"]]
        out.append(b)
    return out
