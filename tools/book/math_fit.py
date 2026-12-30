"""math_fit.py: the formulas of the book for a phone page. A display formula that the page cannot show is laid out
again, then scaled to the page; a wide formula in a line of text is cut into parts that the line may break between.

MathML does not break a line and a reader application does not scroll a formula sideways, so a formula that is
wider than the page is cut off. The primers write their formulas for the wide column of the site. For the Apple
edition (the Kindle edition has text and images), ``build_book.py`` passes the book through this module, in
pandoc's JSON form. For a display formula:

1. A formula that a phone page cannot show at full size (it is wider than ``FITS_EM``) is laid out again for a
   page of ``PAGE_EM``, in steps that change more and more:

   * ``rows``: the annotation column of an ``aligned`` environment (``&& \\text{...}``) and the parts that a
     ``\\qquad`` separates move to rows of their own;
   * ``columns``: a row that is still too wide breaks into lines, and the rest continues on an indented row. A
     line breaks after a comma or a ``\\quad``, before a relation or a binary operator, or at a space of
     ``\\text{}``, outside every bracket. Only a part that is wider than a line by itself breaks inside its
     brackets, and a fraction that is wider than a line gets its numerator or its denominator on several rows;
   * ``lines``: the same, with the left and the right cell of every row on one left-aligned line.

2. ``choose()`` keeps the author's layout when it fits; else it takes the layout that fits with the fewest and
   the best line breaks, or the narrowest.
3. ``wrap()`` puts the formula in a container that scales the font until the formula fits the page, whatever the
   page is (container query units), with a fixed percentage for a reader application that does not know them.

A formula in a line of text cannot break either. One that is wider than ``INLINE_EM`` (``CELL_EM`` in a cell of a
table) becomes several formulas, cut where TeX may break a formula of running text (``inline_parts()``), so that the
line breaks between them. A browser may also break a line on each side of a formula, which puts the comma after it
at the start of the next line: ``keep_together()`` joins a formula to the bracket before it and the punctuation
after it.

LaTeX sets every row of ``aligned`` and ``gathered`` in display style; pandoc writes the environment as a plain
``mtable``, in which a browser sets a fraction smaller, and not every reader application does the same.
``display_rows()`` adds ``displaystyle="true"`` to the table of a display formula, in the book and on the page
where the widths are measured, so that every one sets the rows as LaTeX does. ``operator_space()`` keeps the space
of an operator that has only text beside it, which a browser that follows MathML Core puts around the whole row.

The widths come from the caller: ``fit()`` and ``transform()`` take a ``measure(list of TeX) -> list of widths in
em`` function (the builder converts the formulas with pandoc and measures the MathML in headless Chromium,
``mathwidth.js``). Standard library only. ``tools/ci/tests/test_book_math.py`` holds the rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SCREEN_EM = 20.0      # what a phone page holds, in em of the body font: 340 px / 17 px
SAFETY = 1.08         # the reader's mathematics font can be wider than the one that was measured
FITS_EM = SCREEN_EM / SAFETY        # 18.5 em: up to this measured width a formula has its full size on that page
PAGE_EM = 18.0        # the room that a new layout fills: a little less, so that most formulas keep a margin
INLINE_EM = 12.0      # a formula in a line of text that is wider than this may break where TeX would break it
CELL_EM = 6.0         # the same for a formula in a cell of a table, which has a share of the page
ATTACHED = 14         # a word of at most so many characters that a hyphen or a slash joins to a formula stays with it
QUAD_EM = 1.0         # the indent of a continuation row
SPACE_EM = 0.25       # a space between two words of \text{}
COMMA_EM = 0.3        # the space that an author writes after a comma
COLUMN_EM = 0.8       # what a column of an environment adds to its cell; fit() measures the real value
MIN_COLUMN = 11.0     # a right column with less room than this is not broken into lines: the rows become lines
MIN_STACK = 7.0       # a numerator is not put on rows that are narrower than this
FLOOR = 0.5           # the font is never scaled below this share of the body font
NEAR = 0.97           # among layouts that do not fit, one within 3 % of the narrowest counts as the narrowest
OPEN_UP = 1.1         # a part breaks inside its brackets only if it is this much wider than a line
ROUNDS = 10           # how often fit() asks for the widths that the line breaking still needs

# what the line breaking minimises: lines, then bad places for a break, then lines of unequal length
LINE_COST = 10.0
OVER_COST = 20.0      # for each em that a line is wider than its room: half an em is as bad as one more line
EVEN_COST = 2.0       # times the square of the empty share of a line that is not the last
SHORT, SHORT_COST = 0.15, 3.0       # a first or a last line that is shorter than this share of its room
DEPTH_COST = 12.0     # times the square of the number of brackets around the break
BREAK_COST = {"start": 0.0, "comma": 0.0, "quad": 0.0, "rel": 1.0, "add": 2.0, "mul": 5.0, "text": 6.0, "term": 16.0}
TERM_WORDS = 4        # a \text{} of at most so many words, without punctuation, is a name: "bytes per element"
ALIGNED = 10.0        # the layout that keeps the two columns may cost this much more than plain lines: one line

CMD = re.compile(r"\\[A-Za-z]+\*?")
ENV = re.compile(r"^\s*\\begin\{(aligned|gathered)\}(.*)\\end\{\1\}\s*$", re.S)
ROW_SPACE = re.compile(r"^\s*\[\s*-?[\d.]+\s*(?:pt|em|ex|mm|cm|px)\s*\]")        # the [6pt] of \\[6pt]
LEAD = re.compile(r"^\s*((?:\\q?quad(?![A-Za-z])\s*)+)")                         # the indent an author gave a row
PAIRED = re.compile(r"\\(?:left|right)(?![A-Za-z])")
LONE = re.compile(r"^\s*(?:\\(?:Rightarrow|Longrightarrow|Leftrightarrow|longrightarrow|rightarrow|implies|iff|to)"
                  r"|\\text\{[^{}]{1,12}\})\s*$")
TRAILING = re.compile(r"(?:\s|\\[ ,;:!]|\\q?quad(?![A-Za-z]))+$")                # spacing at the end of a line
PROSE = re.compile(r"[(),;:.!?]")
TEXT_END = re.compile(r"(\\text\{[^{}]*?)\s+\}$")                                 # a \text{} that ends a part with a space
AFTER = re.compile("^[,.;:!?)\\]'\"\u2019\u201d%]+")                                # punctuation that follows a formula
BEFORE = re.compile("[(\\[\"'\u2018\u201c~\u2248]$")                               # a bracket or a sign that leads to it
TOP_TABLE = re.compile(r'(<math\b[^>]*\bdisplay="block"[^>]*>\s*(?:<semantics>\s*)?)<mtable>')
SPACE_LIKE = r"(?:<mtext\b[^>]*>[^<]*</mtext>|<mspace\b[^>]*>\s*</mspace>|<mspace\b[^>]*/>|<mrow>\s*</mrow>)"
LONE_OPERATOR = re.compile(r"(<(?:mrow|mtd)\b[^>]*>(?:%s)+)(<mo>[^<]*</mo>(?:%s)*</(?:mrow|mtd)>)" % (SPACE_LIKE, SPACE_LIKE))
FIRST_OPERATOR = re.compile(r"(<(?:mrow|mtd)\b[^>]*>)(<mo>(?![-+\u2212\u00b1\u2213]<)[^<]*</mo>(?:%s)+</(?:mrow|mtd)>)" % SPACE_LIKE)

OPEN = frozenset({"(", "[", "\\{", "\\lceil", "\\lfloor", "\\langle", "\\lbrace", "\\lvert", "\\lVert"})
CLOSE = frozenset({")", "]", "\\}", "\\rceil", "\\rfloor", "\\rangle", "\\rbrace", "\\rvert", "\\rVert"})
RELATIONS = frozenset({"=", "<", ">", "\\approx", "\\le", "\\ge", "\\leq", "\\geq", "\\neq", "\\ne", "\\equiv", "\\sim",
                       "\\simeq", "\\cong", "\\propto", "\\ll", "\\gg", "\\in", "\\notin", "\\subset", "\\subseteq",
                       "\\to", "\\rightarrow", "\\longrightarrow", "\\mapsto", "\\gets", "\\leftarrow", "\\Rightarrow",
                       "\\Longrightarrow", "\\implies", "\\iff", "\\Leftrightarrow", "\\succ", "\\prec"})
ADDITIVE = frozenset({"+", "-", "\\pm", "\\mp", "\\cup", "\\oplus"})
MULTIPLICATIVE = frozenset({"\\times", "\\cdot", "\\div", "\\circ", "\\cap", "\\otimes"})
SPACERS = frozenset({" ", "\n", "\t", "\\ ", "\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad"})
QUADS = frozenset({"\\quad", "\\qquad"})
FRACTIONS = frozenset({"\\frac", "\\dfrac", "\\tfrac"})
X_ALONE, X_TWICE, X_IN_COLUMN = "x", "x x", "\\begin{array}{l} x \\end{array}"
ZERO_WIDTH_SPACE, EM_SPACE = "\u200b", "\u2003"


# ------------------------------------------------------------------ reading TeX

def tokens(tex: str):
    """The formula as commands (``\\frac``), escaped characters (``\\\\``, ``\\,``) and single characters."""
    i, n = 0, len(tex)
    while i < n:
        if tex[i] == "\\":
            m = CMD.match(tex, i)
            if m:
                yield m.group()
                i = m.end()
            else:
                yield tex[i:i + 2]
                i += 2
        else:
            yield tex[i]
            i += 1


class _Depth:
    """Where a token is: inside braces, an environment, a \\left ... \\right pair or brackets."""

    __slots__ = ("brace", "env", "left", "paren")

    def __init__(self) -> None:
        self.brace = self.env = self.left = self.paren = 0

    def top(self, parens: bool = True) -> bool:
        return self.brace == 0 and self.env == 0 and self.left == 0 and (self.paren == 0 or not parens)

    def feed(self, tok: str) -> None:
        if tok == "{":
            self.brace += 1
        elif tok == "}":
            self.brace -= 1
        elif tok == "\\begin":
            self.env += 1
        elif tok == "\\end":
            self.env -= 1
        elif tok == "\\left":
            self.left += 1
        elif tok == "\\right":
            self.left -= 1
        elif tok in OPEN:
            self.paren += 1
        elif tok in CLOSE:
            self.paren = max(0, self.paren - 1)


def split_top(tex: str, is_sep, parens: bool = False) -> tuple[list[str], list[str]]:
    """(parts, separators): the formula split at the separator tokens that are outside every group."""
    parts, seps, cur = [], [], []
    d = _Depth()
    for tok in tokens(tex):
        if d.top(parens) and is_sep(tok):
            parts.append("".join(cur))
            seps.append(tok)
            cur = []
            continue
        d.feed(tok)
        cur.append(tok)
    parts.append("".join(cur))
    return parts, seps


def parse(tex: str) -> tuple[str | None, list[list[str]]] | None:
    """(environment, rows of cells) of a formula on one line or in one aligned or gathered environment, else None."""
    m = ENV.match(tex)
    if m:
        env, body = m.group(1), m.group(2)
        d = _Depth()
        for tok in tokens(body):
            d.feed(tok)
            if d.env < 0 or d.brace < 0:
                return None                 # two environments side by side, not one around the formula
        if d.env or d.brace:
            return None
        rows = []
        for row in split_top(body, lambda t: t == "\\\\")[0]:
            row = ROW_SPACE.sub("", row, count=1)
            if row.strip():
                rows.append([c.strip() for c in split_top(row, lambda t: t == "&")[0]])
        return (env, rows) if rows else None
    if "\\begin{" in tex or len(split_top(tex, lambda t: t == "\\\\")[0]) > 1:
        return None
    return (None, [[tex.strip()]]) if tex.strip() else None


def _close(toks: list[str], i: int) -> int:
    """The index of the brace that closes the one at toks[i], or -1."""
    depth = 0
    for j in range(i, len(toks)):
        if toks[j] == "{":
            depth += 1
        elif toks[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return -1


def fractions(tex: str) -> list[tuple[int, int, str, str]]:
    """(start, end, numerator, denominator) of each \\frac{..}{..} that is outside every brace group."""
    toks = list(tokens(tex))
    pos = [0]
    for t in toks:
        pos.append(pos[-1] + len(t))
    out, depth, i = [], 0, 0
    while i < len(toks):
        t = toks[i]
        if depth == 0 and t in FRACTIONS:
            j = i + 1
            while j < len(toks) and toks[j].isspace():
                j += 1
            a = _close(toks, j) if j < len(toks) and toks[j] == "{" else -1
            k = a + 1
            while a > 0 and k < len(toks) and toks[k].isspace():
                k += 1
            b = _close(toks, k) if a > 0 and k < len(toks) and toks[k] == "{" else -1
            if b > 0:
                out.append((pos[i], pos[b + 1], "".join(toks[j + 1:a]), "".join(toks[k + 1:b])))
                i = b + 1
                continue
        if t == "{":
            depth += 1
        elif t == "}":
            depth -= 1
        i += 1
    return out


# ------------------------------------------------------------------ rows

@dataclass
class Row:
    cells: list[str]            # one cell, or the left and the right cell of an aligned row
    indent: int = 0             # quads before the last cell; a continuation of an indented row keeps the indent


def split_parts(cell: str) -> list[str]:
    """The cell at its \\qquad separators. A separator with nothing on one side is an indent, not a separator."""
    parts, seps = split_top(cell, lambda t: t == "\\qquad")
    out = [parts[0]]
    for sep, part in zip(seps, parts[1:]):
        if out[-1].strip() and part.strip():
            out.append(part)
        else:
            out[-1] += sep + part
    merged, carry = [], ""
    for i, p in enumerate(out):                 # a lone arrow or a short word joins what follows it
        if LONE.match(p) and i < len(out) - 1:
            carry += p.strip() + " \\quad "
        else:
            merged.append(carry + p.strip())
            carry = ""
    return merged


def structure(tex: str) -> tuple[str | None, list[Row], bool] | None:
    """(environment, rows, changed): annotation columns and \\qquad parts on rows of their own."""
    parsed = parse(tex)
    if parsed is None:
        return None
    env, raw = parsed
    rows: list[Row] = []
    changed = False

    def add(cells: list[str], indent: int) -> int:
        nonlocal changed
        lead = LEAD.match(cells[-1])
        if lead and lead.end() < len(cells[-1]):            # \qquad in front of a row is two quads of indent
            indent += lead.group(1).count("quad") + lead.group(1).count("qquad")
            cells = cells[:-1] + [cells[-1][lead.end():]]
        parts = split_parts(cells[-1])
        changed = changed or len(parts) > 1
        two = len(cells) == 2
        rows.append(Row(cells[:-1] + [parts[0]], indent))
        rows.extend(Row(([""] if two else []) + [p], (indent or 1) if two else 0) for p in parts[1:])
        return indent

    for cells in raw:
        base, notes = (cells[:2], [c for c in cells[2:] if c]) if len(cells) > 2 else (list(cells), [])
        changed = changed or len(cells) > 2
        level = add(base, 0) if any(base) else 0
        for note in notes:                                  # a note stands one level under the row it belongs to
            add(["", note], level + 1)
    return env, rows, changed


def render(env: str | None, rows: list[Row]) -> str:
    """The rows as one environment: aligned keeps its two columns, "lines" is one left-aligned column, anything
    else is centred rows."""
    name = {"aligned": "aligned", "lines": "array"}.get(env, "gathered")
    lines = []
    for r in rows:
        last = "\\quad " * r.indent + r.cells[-1]
        lines.append(" & ".join(r.cells[:-1] + [last]) if len(r.cells) > 1 else last)
    return "\\begin{%s}%s\n%s\n\\end{%s}" % (name, "{l}" if name == "array" else "", " \\\\\n".join(lines), name)


# ------------------------------------------------------------------ where a row may break

@dataclass
class Word:
    text: str
    pre: bool                   # a space before it inside \text{}
    post: bool                  # a space after it: the last word of a \text{...  }


@dataclass
class Piece:
    kind: str                   # what allows a break before it: "start" (nothing), "rel", "add", "mul", "comma",
    items: list = field(default_factory=list)       # "quad", "text" or "term"; the items are TeX strings and Words
    depth: int = 0              # how many brackets are around the break

    @property
    def cost(self) -> float:
        return BREAK_COST[self.kind] + DEPTH_COST * self.depth ** 2

    @property
    def gap(self) -> float:
        """The room between this piece and the one before it on the same line, which neither of the two holds."""
        if isinstance(self.items[0], Word) and self.items[0].pre:
            return SPACE_EM
        return {"comma": COMMA_EM, "quad": QUAD_EM}.get(self.kind, 0.0)


def pieces(cell: str, parens: bool = True) -> list[Piece]:
    """The cell cut where a line may break: before a relation or a binary operator, after a comma, after a quad,
    at a space of \\text{} or a "\\ "; never inside braces, \\left ... \\right or a nested environment, nor (with
    parens) inside brackets."""
    toks = list(tokens(cell))
    out = [Piece("start")]
    d = _Depth()
    prev: str | None = None             # the last token that counts: "operand", "rel", "op", "open" or "comma"
    content = False                     # the current piece holds something
    after: str | None = None            # "comma", "quad" or "text": the next token starts a piece of that kind
    glue = False                        # the next token is a sub- or superscript
    i = 0

    def add(s: str) -> None:
        items = out[-1].items
        if items and isinstance(items[-1], str):
            items[-1] += s
        else:
            items.append(s)

    def start(kind: str) -> None:
        nonlocal content, after
        if content:
            out.append(Piece(kind, depth=d.paren))
            content = False
        after = None

    while i < len(toks):
        tok = toks[i]
        if not d.top(parens):
            add(tok)
            d.feed(tok)
            if d.top(parens):
                prev = "operand"            # a group or a bracket closed
            i += 1
            continue
        if glue:
            add(tok)
            d.feed(tok)
            glue = False
            content = True
            prev = "open" if not d.top(parens) else "operand"
            i += 1
            continue
        if tok in SPACERS:
            add(tok)
            if prev == "operand" and after != "comma":
                if tok in QUADS:
                    after = "quad"
                elif tok == "\\ " and after is None:
                    after = "text"              # a space that the author wrote between two parts
            i += 1
            continue
        if tok == "{" and i + 1 < len(toks) and toks[i + 1] == "}":
            add("{}")                       # the empty group in front of a binary operator at the start of a row
            i += 2
            continue
        if tok in ("^", "_"):
            add(tok)
            glue = True
            i += 1
            continue
        if tok == "\\text" and i + 1 < len(toks) and toks[i + 1] == "{":
            j = _close(toks, i + 1)
            inner = "".join(toks[i + 2:j]) if j > 0 else ""
            if inner.strip() and "\\" not in inner and "{" not in inner:
                words = inner.split()
                name = len(words) <= TERM_WORDS and inner == inner.strip() and not PROSE.search(inner)
                for k, word in enumerate(words):
                    pre = inner[:1].isspace() if k == 0 else True
                    if after:
                        start(after)
                    elif pre:
                        start("term" if name else "text")
                    out[-1].items.append(Word(word, pre, inner[-1:].isspace() and k == len(words) - 1))
                    content = True
                prev = "operand"
                after = "text" if inner[-1:].isspace() else None
                i = j + 1
                continue
        if tok == "\\mathrel" and i + 1 < len(toks) and toks[i + 1] == "{":
            j = _close(toks, i + 1)
            if j > 0:
                if after == "comma":
                    start("comma")
                elif prev not in (None, "rel"):
                    start("rel")
                after = None
                add("".join(toks[i:j + 1]))
                content, prev = True, "rel"
                i = j + 1
                continue
        binary = tok in ADDITIVE or tok in MULTIPLICATIVE
        if after == "comma":
            start("comma")
        elif tok in RELATIONS and prev not in (None, "rel"):
            start("rel")
        elif binary and prev == "operand":
            start("add" if tok in ADDITIVE else "mul")
        elif after and tok not in CLOSE and tok not in ".;:!?'":
            start(after)
        after = None
        add(tok)
        d.feed(tok)
        content = True
        if tok in RELATIONS:
            prev = "rel"
        elif binary:
            prev = "op"
        elif tok == "," and not (i + 1 < len(toks) and toks[i + 1].isdigit() and i > 0 and toks[i - 1].isdigit()):
            prev, after = "comma", "comma"          # not the comma inside 1,000
        elif not d.top(parens) or tok in OPEN:
            prev = "open"
        else:
            prev = "operand"
        i += 1
    return [p for p in out if p.items]


def render_line(line: list[Piece]) -> str:
    """The pieces of one line as TeX: the words of one \\text{} together again, no space at the ends of the line."""
    items = [it for p in line for it in p.items]
    out, k = [], 0
    while k < len(items):
        if isinstance(items[k], str):
            out.append(items[k])
            k += 1
            continue
        text = ""
        while k < len(items) and isinstance(items[k], Word):
            w = items[k]
            if w.pre and (text or k > 0):
                text += " "
            text += w.text
            if w.post and k < len(items) - 1:
                text += " "
            k += 1
        out.append("\\text{" + text + "}")
    tex = TRAILING.sub("", "".join(out)).lstrip()        # not strip(): the space of a trailing "\\ " belongs to it
    return ("{}" + tex) if line and line[0].kind in ("rel", "add", "mul") and not tex.startswith("{}") else tex


def inner_pieces(piece: Piece, unpair: bool = False) -> list[Piece]:
    """The piece cut inside its brackets too, for a piece that is wider than a line; [piece] when it has no such
    place. With unpair, a \\left ... \\right pair becomes a pair of fixed size first, because the two cannot be on
    different rows."""
    tex = render_line([Piece("start", piece.items)])
    if unpair:
        if "\\left." in tex or "\\right." in tex or not PAIRED.search(tex):
            return [piece]
        size = "\\Big" if any(f in tex for f in FRACTIONS) else "\\big"
        tex = PAIRED.sub(lambda m: size, tex)
    sub = pieces(tex, parens=False)
    if len(sub) < 2:
        return [piece]
    sub[0].kind, sub[0].depth = piece.kind, piece.depth
    first, last = piece.items[0], piece.items[-1]
    if isinstance(first, Word) and isinstance(sub[0].items[0], Word):
        sub[0].items[0].pre = first.pre
    if isinstance(last, Word) and isinstance(sub[-1].items[-1], Word):
        sub[-1].items[-1].post = last.post
    return sub


def _operator(tex: str) -> int:
    """How many characters of the part are the relation or the binary operator that it starts with."""
    toks = list(tokens(tex))
    i = end = 0
    seen = False
    while i < len(toks):
        tok = toks[i]
        if tok.isspace() or (tok == "{" and i + 1 < len(toks) and toks[i + 1] == "}" and not seen):
            i += 1 if tok.isspace() else 2                  # the empty group in front of the operator
        elif tok == "\\mathrel" and i + 1 < len(toks) and toks[i + 1] == "{" and _close(toks, i + 1) > 0:
            i = _close(toks, i + 1) + 1
            seen, end = True, i
        elif tok in RELATIONS or (not seen and (tok in ADDITIVE or tok in MULTIPLICATIVE)):
            i += 1
            seen, end = True, i
        else:
            break
    return len("".join(toks[:end]))


def inline_parts(tex: str) -> list[tuple[str, str]]:
    """(the gap before the part, the part) for a formula in a line of text, cut where TeX may break such a formula:
    after a relation, a binary operator or a comma, outside braces and \\left ... \\right, and between the words
    of a \\text{}. The gap is a space, an em space (the author's \\quad) or a zero-width space: the space that an
    operator or a comma has around it is in the part that ends with it."""
    out: list[tuple[str, str]] = []
    for piece in pieces(tex, parens=False):
        part = render_line([Piece("start", piece.items)])
        gap = {"quad": EM_SPACE, "text": " ", "term": " "}.get(piece.kind, ZERO_WIDTH_SPACE)
        if piece.kind in ("rel", "add", "mul") and out:
            n = _operator(part)
            head, part = part[:n].replace("{}", "", 1).strip(), part[n:].strip()
            if head:
                out[-1] = (out[-1][0], out[-1][1] + " " + head)
        if part:
            out.append((gap if out else "", TEXT_END.sub(r"\1}", part)))
    return out


def _width(width, p: Piece) -> float:
    w = width(render_line([p]))
    if w is None:
        raise LookupError
    return w


def stack_fraction(piece: Piece, width, room: float, column: float = COLUMN_EM) -> Piece | None:
    """The piece with the numerator and the denominator of its widest fraction on rows that fit `room`; None when
    the piece has no fraction, or when neither of the two breaks."""
    total = _width(width, piece)
    best = None
    for n, item in enumerate(piece.items):
        if not isinstance(item, str):
            continue
        for start, end, num, den in fractions(item):
            wn, wd = width(num), width(den)
            if wn is None or wd is None:
                raise LookupError
            if best is None or max(wn, wd) > best[0]:
                best = (max(wn, wd), n, start, end, (num, wn), (den, wd))
    if best is None:
        return None
    wide, n, start, end, *parts = best
    room_in = max(MIN_STACK, room - max(0.0, total - wide) - column)        # the rows are a table of one column
    out, changed = [parts[0][0], parts[1][0]], False
    for k in sorted((0, 1), key=lambda k: -parts[k][1]):                    # the wider of the two first
        part, w = parts[k]
        lines = pack(pieces(part), width, room_in, room_in, stack=False)[0] if w > room_in else []
        if len(lines) > 1:
            out[k] = "\\begin{gathered} " + " \\\\ ".join(render_line(ln) for ln in lines) + " \\end{gathered}"
            changed = True
            # a row that is wider than the room makes the fraction that wide: the other part may then use it
            room_in = max([room_in] + [sum(_width(width, q) for q in ln) + sum(q.gap for q in ln[1:]) for ln in lines])
    if not changed:
        return None
    item = piece.items[n]
    items = list(piece.items)
    items[n] = item[:start] + "\\frac{" + out[0] + "}{" + out[1] + "}" + item[end:]
    new = Piece(piece.kind, items, piece.depth)
    return new if _width(width, new) < total else None


def pack(line: list[Piece], width, first: float, rest: float, stack: bool = True,
         column: float = COLUMN_EM) -> tuple[list[list[Piece]], float]:
    """(lines, cost): the pieces on lines, with `first` em of room for the first line and `rest` for the others.

    The lines are the ones with the smallest sum of LINE_COST for each line, the cost of each place where a line
    breaks, OVER_COST for each em over the room, and a little for a line that is not full. A piece that is wider
    than a line gives way to its inner pieces, and a fraction in it to rows.
    """
    flat: list[Piece] = []
    for p in line:
        if _width(width, p) <= rest * OPEN_UP:
            flat.append(p)
            continue
        for q in inner_pieces(p):
            if stack and _width(width, q) > rest * OPEN_UP:
                q = stack_fraction(q, width, rest, column) or q
            flat.extend(inner_pieces(q, unpair=True) if _width(width, q) > rest * OPEN_UP else [q])
    n = len(flat)
    w = [_width(width, p) for p in flat]
    gap = [p.gap for p in flat]
    # a piece that no line can hold decides the width; the other lines may then be as wide as it is
    over = max([0.0, w[0] - first] + [x - rest for x in w[1:]])
    first, rest = first + over, rest + over
    best = [0.0] + [float("inf")] * n
    back = [0] * (n + 1)
    for j in range(1, n + 1):
        used = 0.0
        for i in range(j - 1, -1, -1):
            used += w[i] + (gap[i + 1] if i + 1 < j else 0.0)
            room = first if i == 0 else rest
            cost = best[i] + LINE_COST + (flat[i].cost if i else 0.0)
            if used > room:
                cost += OVER_COST * (used - room)
            elif j < n:
                cost += EVEN_COST * ((room - used) / room) ** 2
            if (i == 0) != (j == n) and used < SHORT * room:       # a short first or last line, of two or more
                cost += SHORT_COST
            if cost < best[j]:
                best[j], back[j] = cost, i
    lines, j = [], n
    while j > 0:
        lines.append(flat[back[j]:j])
        j = back[j]
    return lines[::-1], best[n] + OVER_COST * over


def _joined(r: Row) -> str:
    return " ".join(c for c in r.cells if c)


def break_rows(env: str | None, rows: list[Row], width, columns: bool,
               column: float = COLUMN_EM) -> tuple[list[Row], float] | None:
    """(rows, cost): the rows with every long row broken into lines. `width` gives the em of a TeX string.

    With `columns` an aligned environment keeps its two columns and only the right cells break; without, the two
    cells of a row are one left-aligned line. `column` is the room that a column of the environment takes for
    itself. None when the layout does not apply or a width is missing.
    """
    out: list[Row] = []
    total = 0.0
    try:
        if columns:
            lefts = [width(r.cells[0]) for r in rows if len(r.cells) == 2 and r.cells[0]]
            if env != "aligned" or not lefts or None in lefts:
                return None
            page = PAGE_EM - 2 * column
            room = page - max(lefts)
            if room < MIN_COLUMN:
                return None
            for r in rows:
                two = len(r.cells) == 2
                budget = (room if two else page) - r.indent * QUAD_EM
                deeper = 0 if r.indent else 1
                lines, cost = pack(pieces(r.cells[-1]), width, budget, budget - deeper * QUAD_EM, column=column)
                total += cost
                out.append(Row(r.cells[:-1] + [render_line(lines[0])], r.indent))
                out.extend(Row(([""] if two else []) + [render_line(ln)], r.indent + deeper) for ln in lines[1:])
        else:
            page = PAGE_EM - column
            labelled = any(len(r.cells) == 2 and r.cells[0] for r in rows)
            for n, r in enumerate(rows):
                # where rows have a left cell, a row with nothing in it continues the row above
                indent = max(r.indent, 1) if labelled and n and len(r.cells) == 2 and not r.cells[0] else r.indent
                budget = page - indent * QUAD_EM
                deeper = 0 if indent else 1
                lines, cost = pack(pieces(_joined(r)), width, budget, budget - deeper * QUAD_EM, column=column)
                total += cost
                out.append(Row([render_line(lines[0])], indent))
                out.extend(Row([render_line(ln)], indent + deeper) for ln in lines[1:])
    except LookupError:
        return None
    return out, total


# ------------------------------------------------------------------ the layouts of one formula

@dataclass
class Layout:
    name: str                   # "author", "rows", "columns" or "lines"
    tex: str
    cost: float = 0.0           # what its line breaks cost; 0 for a layout that breaks no row
    width: float | None = None  # in em, when it is measured


def row_layouts(tex: str) -> list[Layout]:
    """The layouts that need no width: the rows of structure(), when they differ from the author's."""
    s = structure(tex)
    return [Layout("rows", render(s[0], s[1]))] if s and s[2] else []


def broken_layouts(tex: str, width, column: float = COLUMN_EM) -> list[Layout]:
    """The layouts that break long rows. `width` gives the em of a part of a row."""
    s = structure(tex)
    if s is None:
        return []
    env, rows, _ = s
    out = []
    for name, columns in (("columns", True), ("lines", False)):
        new = break_rows(env, rows, width, columns, column)
        if new is not None and (len(new[0]) > len(rows) or not columns):
            out.append(Layout(name, render("aligned" if columns else "lines", new[0]),
                              new[1] - (ALIGNED if columns else 0.0)))
    return out


def choose(candidates: list[Layout]) -> Layout:
    """The layout to use. The candidates are in order of change, the author's own first.

    Among the layouts that a phone page shows at full size, the one whose line breaks cost least wins, and the
    earlier one wins a tie: so the author's layout wins when it fits. When none fits, the same holds among the
    narrowest ones.
    """
    measured = [c for c in candidates if c.width is not None]
    if not measured or candidates[0].width is None:
        return candidates[0]
    pool = [c for c in measured if c.width <= FITS_EM]
    if not pool:
        narrowest = min(c.width for c in measured)
        pool = [c for c in measured if c.width * NEAR <= narrowest]
    return min(pool, key=lambda c: c.cost)


def estimate(tex: str) -> float:
    """A rough width in em, for a part that is not measured yet: fit() measures it before it uses a layout."""
    plain = re.sub(r"\\[A-Za-z]+\*?|\\.|[{}_^&\s]", "", tex)
    return 0.5 * len(plain) + 0.5 * len(CMD.findall(tex))


def in_line(tex: str) -> str:
    """The part between two letters: what it is measured as. An operator at the start or the end of the part then
    gets the space that it has inside a line (alone, a browser sets it as a sign)."""
    return "x " + tex + " x"


def fit(texs: list[str], measure) -> list[tuple[str, str, float | None]]:
    """(layout name, TeX, width in em) for each display formula.

    `measure` is called a few times with lists of TeX: for the formulas and their row layouts, for the parts of
    the rows of the wide ones (at most ROUNDS times, until the line breaking has every width it asks for), and for
    the broken layouts.
    """
    known: dict[str, float | None] = {}

    def learn(strings) -> None:
        missing = [s for s in dict.fromkeys(strings) if s not in known]
        if missing:
            known.update(zip(missing, measure(missing)))

    unique = list(dict.fromkeys(texs))
    plain = {t: row_layouts(t) for t in unique}
    learn(unique + [x.tex for t in unique for x in plain[t]] + [X_ALONE, X_TWICE, X_IN_COLUMN])
    letters = known[X_TWICE] or 0.0
    column = COLUMN_EM if None in (known[X_IN_COLUMN], known[X_ALONE]) else known[X_IN_COLUMN] - known[X_ALONE]
    wide = [t for t in unique if known[t] is not None and known[t] > FITS_EM]
    broken: dict[str, list[Layout]] = {}
    pending = list(wide)
    for last in [False] * (ROUNDS - 1) + [True]:
        asked: list[str] = []

        def width(s: str) -> float | None:
            key = in_line(s)
            if key in known:
                return None if known[key] is None else max(0.0, known[key] - letters)
            asked.append(key)
            return None if last else estimate(s)

        still = []
        for t in pending:
            before = len(asked)
            layouts = broken_layouts(t, width, column)
            if len(asked) > before and not last:
                still.append(t)
            else:
                broken[t] = layouts
        learn(asked if not last else [])
        pending = still
        if not pending:
            break
    learn(x.tex for t in wide for x in broken.get(t, []))
    out = {}
    for t in unique:
        candidates = [Layout("author", t)] + (plain[t] + broken[t] if t in broken else [])
        for c in candidates:
            c.width = known[c.tex]
        best = choose(candidates)
        out[t] = (best.name, best.tex, best.width)
    return [out[t] for t in texs]


def display_rows(xhtml: str) -> tuple[str, int]:
    """(document, how many changed): the rows of a display formula that is one environment, in display style.

    For pandoc's MathML, in the book and on the page where the widths are measured: see the module's docstring.
    """
    return TOP_TABLE.subn(r'\1<mtable displaystyle="true">', xhtml)


def operator_space(xhtml: str) -> tuple[str, int]:
    """(document, how many changed): an operator whose row holds nothing else but text keeps its space.

    MathML Core calls such a row an embellished operator and puts the operator's space around the row, not around
    the operator: "peak × bytes" is set as " peak×bytes ". The rows of a formula that is broken into lines or into
    parts are often like that. An empty identifier before the operator makes the row an ordinary one. It has no
    width, and a browser that sets the space at the operator anyway shows the same as before. A plus or a minus
    that starts its row is a sign and stays as it is.
    """
    text, inside = LONE_OPERATOR.subn(r"\1<mi></mi>\2", xhtml)
    text, first = FIRST_OPERATOR.subn(r"\1<mi></mi>\2", text)
    return text, inside + first


def for_readers(xhtml: str) -> tuple[str, int]:
    """Both changes to pandoc's MathML, for the book and for the page where the widths are measured."""
    text, rows = display_rows(xhtml)
    text, operators = operator_space(text)
    return text, rows + operators


# ------------------------------------------------------------------ the document

def wrap(tex: str, width: float | None) -> dict:
    """The formula as a block that scales its font so that `width` em fit the page.

    The second font-size is for a reader application that knows container query units: the font is the width of
    the page divided by the em that the formula needs, and never larger than the text. The first one is for the
    others: the share at which the formula fits PAGE_EM.
    """
    para = {"t": "Para", "c": [{"t": "Math", "c": [{"t": "DisplayMath"}, tex]}]}
    if width is None:
        return para
    w = max(1.0, width * SAFETY)
    fixed = int(max(FLOOR, min(1.0, PAGE_EM / max(1.0, width))) * 100)
    style = f"font-size: {fixed}%; font-size: clamp({FLOOR}em, calc(100cqw / {w:.1f}), 1em);"
    return {"t": "Div", "c": [["", ["eq"], []], [{"t": "Div", "c": [["", ["eq-fit"], [["style", style]]], [para]]}]]}


def _is_display(x: dict) -> bool:
    return x["t"] == "Math" and x["c"][0]["t"] == "DisplayMath"


def _cells(table: dict):
    """Every cell of a pandoc table: [attr, alignment, row span, column span, blocks]."""
    _attr, _caption, _colspecs, head, bodies, foot = table["c"]
    for row in list(head[1]) + [r for body in bodies for r in body[2] + body[3]] + list(foot[1]):
        yield from row[1]


def _walk(blocks: list, visit, cell: bool = False) -> list:
    """The blocks with every paragraph passed through visit(block, cell) -> list of blocks; cell says that the
    paragraph is in a cell of a table."""
    out = []
    for b in blocks:
        t = b["t"]
        if t in ("Para", "Plain"):
            out.extend(visit(b, cell))
            continue
        if t == "BlockQuote":
            b["c"] = _walk(b["c"], visit, cell)
        elif t in ("Div", "Figure"):
            b["c"][-1] = _walk(b["c"][-1], visit, cell)
        elif t == "BulletList":
            b["c"] = [_walk(item, visit, cell) for item in b["c"]]
        elif t == "OrderedList":
            b["c"][1] = [_walk(item, visit, cell) for item in b["c"][1]]
        elif t == "DefinitionList":
            b["c"] = [[term, [_walk(d, visit, cell) for d in defs]] for term, defs in b["c"]]
        elif t == "Table":
            for c in _cells(b):
                c[4] = _walk(c[4], visit, True)
        out.append(b)
    return out


def _is_inline(x: dict) -> bool:
    return x["t"] == "Math" and x["c"][0]["t"] == "InlineMath"


# where an inline element keeps its own inlines: the whole content, or the given place in it
INSIDE = {"Emph": None, "Strong": None, "Underline": None, "Strikeout": None, "Superscript": None, "Subscript": None,
          "SmallCaps": None, "Quoted": 1, "Cite": 1, "Span": 1, "Link": 1}


def _map_inlines(inlines: list, change) -> list:
    """The inlines with change(inline) -> list of inlines in place of each one, also inside bold text and the like."""
    out = []
    for x in inlines:
        if x["t"] in INSIDE:
            k = INSIDE[x["t"]]
            if k is None:
                x["c"] = _map_inlines(x["c"], change)
            else:
                x["c"][k] = _map_inlines(x["c"][k], change)
            out.append(x)
        else:
            out.extend(change(x))
    return out


def _head(text: str) -> str:
    """What stays with a formula of the text that follows it without a space: "," or ")." or "-dimensional"."""
    if text[0] in "-/" and len(text) <= ATTACHED:
        return text
    m = AFTER.match(text)
    return m.group(0) if m else ""


def _tail(text: str) -> str:
    """What stays with a formula of the text that leads to it without a space: "(" or "top-"."""
    if text[-1] in "-/" and len(text) <= ATTACHED:
        return text
    m = BEFORE.search(text)
    return m.group(0) if m else ""


def keep_together(inlines: list, stats: dict | None = None) -> list:
    """The inlines with every formula of running text in one span with the bracket before it and the punctuation
    after it, so that no line starts with a comma: a browser may break a line on each side of a formula."""
    out: list = []
    rest = list(inlines)
    while rest:
        x = rest.pop(0)
        if x["t"] in INSIDE:
            k = INSIDE[x["t"]]
            if k is None:
                x["c"] = keep_together(x["c"], stats)
            else:
                x["c"][k] = keep_together(x["c"][k], stats)
        if not _is_inline(x):
            out.append(x)
            continue
        before = _tail(out[-1]["c"]) if out and out[-1]["t"] == "Str" and out[-1]["c"] else ""
        if before:
            lead = out.pop()["c"][:-len(before)]
            if lead:
                out.append({"t": "Str", "c": lead})
        after = _head(rest[0]["c"]) if rest and rest[0]["t"] == "Str" and rest[0]["c"] else ""
        if after:
            left = rest.pop(0)["c"][len(after):]
            if left:
                rest.insert(0, {"t": "Str", "c": left})
        if before or after:
            if stats is not None:
                stats["formulas_inline_kept"] = stats.get("formulas_inline_kept", 0) + 1
            inside = ([{"t": "Str", "c": before}] if before else []) + [x] + ([{"t": "Str", "c": after}] if after else [])
            out.append({"t": "Span", "c": [["", ["keep"], []], inside]})
        else:
            out.append(x)
    return out


def split_inline(texs: list[str], measure, limit: float = INLINE_EM) -> dict[str, list[tuple[str, str]]]:
    """The parts of each formula of running text that is wider than limit em and has a place to break."""
    unique = list(dict.fromkeys(texs))
    out = {}
    for tex, width in zip(unique, measure(unique) if unique else []):
        if width is not None and width > limit:
            parts = inline_parts(tex)
            if len(parts) > 1:
                out[tex] = parts
    return out


def transform(blocks: list, measure, stats: dict | None = None, measure_inline=None) -> list:
    """The blocks with every display formula fitted to a phone page, and every wide formula of running text in
    parts that a line may break between; counts go into stats.

    measure(texs) gives the width in em of each formula as a display formula (None for one that it cannot set),
    and measure_inline(texs) the width in a line of text (measure, if there is none). A formula of running text
    may break when it is wider than INLINE_EM, or than CELL_EM in a cell of a table, and it stays on one line with
    the punctuation beside it (a span of the class "keep", which the book's style sheet must keep from wrapping).
    A display formula in a cell stays as it is.
    """
    stats = stats if stats is not None else {}
    texs: list[str] = []
    inline: dict[bool, list[str]] = {False: [], True: []}                  # in running text, in a cell of a table

    def collect(b: dict, cell: bool) -> list:
        if not cell:
            texs.extend(x["c"][1] for x in b["c"] if _is_display(x))

        def note(x: dict) -> list:
            if _is_inline(x):
                inline[cell].append(x["c"][1])
            return [x]

        _map_inlines(b["c"], note)
        return [b]

    blocks = _walk(blocks, collect)
    fitted = iter(fit(texs, measure)) if texs else iter(())
    parts = {cell: split_inline(inline[cell], measure_inline or measure, CELL_EM if cell else INLINE_EM) for cell in (False, True)}
    if inline[False] or inline[True]:
        stats["formulas_inline"] = len(inline[False]) + len(inline[True])

    def replace(b: dict, cell: bool) -> list:
        def split(x: dict) -> list:
            if not (_is_inline(x) and x["c"][1] in parts[cell]):
                return [x]
            stats["formulas_inline_split"] = stats.get("formulas_inline_split", 0) + 1
            out = []
            for gap, part in parts[cell][x["c"][1]]:
                if gap:
                    out.append({"t": "Space"} if gap == " " else {"t": "Str", "c": gap})
                out.append({"t": "Math", "c": [{"t": "InlineMath"}, part]})
            return out

        b["c"] = keep_together(_map_inlines(b["c"], split), stats)
        if cell or not any(_is_display(x) for x in b["c"]):
            return [b]
        out, run = [], []

        def flush() -> None:
            while run and run[0]["t"] in ("Space", "SoftBreak", "LineBreak"):
                run.pop(0)
            while run and run[-1]["t"] in ("Space", "SoftBreak", "LineBreak"):
                run.pop()
            if run:
                out.append({"t": b["t"], "c": list(run)})
            run.clear()

        for x in b["c"]:
            if not _is_display(x):
                run.append(x)
                continue
            flush()
            name, tex, width = next(fitted)
            stats["formulas"] = stats.get("formulas", 0) + 1
            if name != "author":
                stats["formulas_laid_out"] = stats.get("formulas_laid_out", 0) + 1
            if width is not None and width > FITS_EM:
                stats["formulas_scaled"] = stats.get("formulas_scaled", 0) + 1
            if width is not None:
                stats["formula_widest"] = max(stats.get("formula_widest", 0.0), width)
            out.append(wrap(tex, width))
        flush()
        return out

    return _walk(blocks, replace)
