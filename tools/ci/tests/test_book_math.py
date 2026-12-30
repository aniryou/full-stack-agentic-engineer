"""tools/book/math_fit.py: a display formula that a phone page cannot show is laid out again, then scaled; a wide
formula in a line of text is cut into parts that the line may break between, and it keeps its punctuation.

The module takes its widths from the caller. Here a stand-in gives them (``em`` below: half an em for a character),
so the tests need neither pandoc nor a browser; the last two run pandoc when it is installed, to see that pandoc
can read everything the module writes. Standard library and pytest.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("math_fit", ROOT / "tools" / "book" / "math_fit.py")
mf = importlib.util.module_from_spec(SPEC)
sys.modules["math_fit"] = mf
SPEC.loader.exec_module(mf)

WHOLE = re.compile(r"^\\begin\{(aligned|gathered|array)\}(?:\{l\})?(.*)\\end\{\1\}$", re.S)
SILENT = re.compile(r"\\(?:text|mathrm|mathit|operatorname|texttt|mathtt|left|right|big|Big|frac|begin|end)(?![A-Za-z])")

ALIGNED = r"""\begin{aligned}
\text{first} &= aaaa + bbbb + cccc + dddd + eeee + ffff + gggg + hhhh && \text{a note on it} \\
\text{second} &= k
\end{aligned}"""
LONG = r"y = aaaa + bbbb + cccc + dddd + eeee + ffff + gggg + hhhh + iiii + jjjj"
SHORT = r"E = mc^2"
FRACTION = r"t = \frac{aaaa + bbbb + cccc + dddd + eeee + ffff + gggg + hhhh + iiii}{k \times m}"


def em(tex: str) -> float:
    """A stand-in for the browser: half an em for a character, 0.6 em for a command such as \\alpha, 1 em for a
    quad; a fraction is as wide as the wider of its two parts; an environment is as wide as its widest row, plus
    0.8 em for each of its columns."""
    tex = tex.strip()
    m = WHOLE.match(tex)
    if m:
        rows = [mf.split_top(r, lambda t: t == "&")[0] for r in mf.split_top(m.group(2), lambda t: t == "\\\\")[0]]
        return max(sum(em(c) for c in row) for row in rows) + 0.8 * max(len(row) for row in rows)
    found = mf.fractions(tex)
    if found:
        total, last = 0.0, 0
        for start, end, num, den in found:
            total += em(tex[last:start]) + max(em(num), em(den)) + 0.2
            last = end
        return total + em(tex[last:])
    quads = len(re.findall(r"\\quad(?![A-Za-z])", tex)) + 2 * len(re.findall(r"\\qquad(?![A-Za-z])", tex))
    tex = re.sub(r"\\q?quad(?![A-Za-z])", "", SILENT.sub("", tex))
    plain = re.sub(r"\\[A-Za-z]+|\\.|[{}_^&\s]", "", tex)
    return round(quads + 0.6 * len(re.findall(r"\\[A-Za-z]+", tex)) + 0.5 * len(plain), 2)


def measure(texs: list[str]) -> list[float]:
    return [em(t) for t in texs]


def cut(cell: str, parens: bool = True) -> list[tuple[str, int, str]]:
    return [(p.kind, p.depth, mf.render_line([p])) for p in mf.pieces(cell, parens)]


def lines_of(tex: str, first: float = 17.2, rest: float = 16.2) -> list[str]:
    return [mf.render_line(line) for line in mf.pack(mf.pieces(tex), em, first, rest)[0]]


# ------------------------------------------------------------------ reading TeX

def test_a_formula_is_one_line_or_one_environment_of_rows_and_cells():
    assert mf.parse(SHORT) == (None, [[SHORT]])
    assert mf.parse(r"\begin{aligned} a &= b \\[6pt] c &= \frac{d}{e} && \text{note} \end{aligned}") == (
        "aligned", [["a", "= b"], ["c", r"= \frac{d}{e}", "", r"\text{note}"]])
    assert mf.parse(r"\begin{gathered} a \\ b \end{gathered}") == ("gathered", [["a"], ["b"]])
    # not one environment around the formula, and an environment the module does not lay out
    assert mf.parse(r"\begin{aligned} a \end{aligned} + \begin{aligned} b \end{aligned}") is None
    assert mf.parse(r"x = \begin{cases} 1 \\ 2 \end{cases}") is None


def test_only_a_fraction_outside_every_brace_group_is_found():
    tex = r"a + \frac{b}{c} + {\frac{x}{y}} + \dfrac {u}{\frac{v}{w}}"
    assert [(num, den) for _, _, num, den in mf.fractions(tex)] == [("b", "c"), ("u", r"\frac{v}{w}")]
    start, end, _, _ = mf.fractions(tex)[0]
    assert tex[start:end] == r"\frac{b}{c}"


# ------------------------------------------------------------------ rows

def test_a_note_column_and_a_qquad_part_get_rows_of_their_own():
    env, rows, changed = mf.structure(r"""\begin{aligned}
a &= b + c && \text{the first note} \\
d &= e \qquad f = g \\
&\qquad + h
\end{aligned}""")
    assert (env, changed) == ("aligned", True)
    assert [(r.cells, r.indent) for r in rows] == [
        (["a", "= b + c"], 0), (["", r"\text{the first note}"], 1),         # the note, one level under its row
        (["d", "= e"], 0), (["", "f = g"], 1),                              # the part after the \qquad
        (["", "+ h"], 2)]                                                   # a \qquad in front of a row is its indent
    assert mf.render(env, rows) == ("\\begin{aligned}\na & = b + c \\\\\n & \\quad \\text{the first note} \\\\\n"
                                    "d & = e \\\\\n & \\quad f = g \\\\\n & \\quad \\quad + h\n\\end{aligned}")


def test_a_lone_arrow_joins_the_part_that_follows_it_and_a_plain_formula_is_unchanged():
    env, rows, changed = mf.structure(r"a = b \qquad \Rightarrow \qquad c = d")
    assert (env, changed) == (None, True)
    assert [r.cells for r in rows] == [["a = b"], [r"\Rightarrow \quad c = d"]]
    assert mf.render(env, rows) == "\\begin{gathered}\na = b \\\\\n\\Rightarrow \\quad c = d\n\\end{gathered}"
    assert mf.structure(SHORT) == (None, [mf.Row([SHORT])], False)
    assert mf.row_layouts(SHORT) == [] and [x.name for x in mf.row_layouts(ALIGNED)] == ["rows"]


# ------------------------------------------------------------------ where a row may break

def test_a_line_may_break_before_a_relation_or_an_operator_and_after_a_comma_or_a_quad():
    assert cut(r"y = a + b \times c - d") == [("start", 0, "y"), ("rel", 0, "{}= a"), ("add", 0, "{}+ b"),
                                              ("mul", 0, r"{}\times c"), ("add", 0, "{}- d")]
    assert cut(r"a = 1,000 \quad b \le 2") == [("start", 0, "a"), ("rel", 0, "{}= 1,000"), ("quad", 0, "b"),
                                               ("rel", 0, r"{}\le 2")]
    # a sign is not an operator, and nothing breaks inside a sub- or superscript or a \mathrel{}
    assert cut(r"x^{-1} = -y + e^{-t}") == [("start", 0, "x^{-1}"), ("rel", 0, "{}= -y"), ("add", 0, "{}+ e^{-t}")]
    assert cut(r"s \mathrel{/}= \sqrt{2}") == [("start", 0, "s"), ("rel", 0, r"{}\mathrel{/}= \sqrt{2}")]


def test_brackets_stay_whole_until_a_part_must_open():
    cell = r"f(a, b) = \max(a + b, c)"
    assert cut(cell) == [("start", 0, "f(a, b)"), ("rel", 0, r"{}= \max(a + b, c)")]
    assert cut(cell, parens=False) == [("start", 0, "f(a,"), ("comma", 1, "b)"), ("rel", 0, r"{}= \max(a"),
                                       ("add", 1, "{}+ b,"), ("comma", 1, "c)")]
    inside, outside = mf.Piece("add", ["+ b"], depth=1), mf.Piece("add", ["+ b"])
    assert inside.cost == outside.cost + mf.DEPTH_COST and mf.Piece("add", ["+ b"], depth=2).cost > 2 * inside.cost


def test_a_name_of_a_few_words_costs_more_to_split_than_prose():
    assert cut(r"\text{bytes per element} \times \text{count (of all, every one)}") == [
        ("start", 0, r"\text{bytes}"), ("term", 0, r"\text{per}"), ("term", 0, r"\text{element}"),
        ("mul", 0, r"{}\times \text{count}"), ("text", 0, r"\text{(of}"), ("text", 0, r"\text{all,}"),
        ("text", 0, r"\text{every}"), ("text", 0, r"\text{one)}")]
    assert mf.BREAK_COST["term"] > mf.BREAK_COST["text"] > mf.BREAK_COST["add"] > mf.BREAK_COST["comma"]
    assert cut(r"a\ b") == [("start", 0, "a"), ("text", 0, "b")]       # a space that the author wrote


def test_the_words_of_one_text_are_together_again_on_a_line():
    parts = mf.pieces(r"\text{bytes per element} \times \text{count}")
    assert mf.render_line(parts[:3]) == r"\text{bytes per element}"
    assert mf.render_line(parts[1:]) == r"\text{per element} \times \text{count}"
    assert mf.render_line(parts[3:]) == r"{}\times \text{count}"        # the operator keeps its space at a line start
    assert mf.render_line(mf.pieces(r"a + b \quad")) == "a + b"          # no spacing at the end of a line


# ------------------------------------------------------------------ lines

def test_a_row_that_fits_is_one_line_and_a_long_row_breaks_before_an_operator():
    assert lines_of(SHORT) == [SHORT]
    assert lines_of(LONG) == ["y = aaaa + bbbb + cccc + dddd + eeee + ffff", "{}+ gggg + hhhh + iiii + jjjj"]
    for line, room in zip(lines_of(LONG), (17.2, 16.2)):
        assert em(line) <= room


def test_a_break_outside_brackets_is_taken_before_one_inside():
    tex = r"y = f(aaaa + bbbb) + g(cccc + dddd) + h(eeee + ffff) + k(gggg + hhhh)"
    assert lines_of(tex) == ["y = f(aaaa + bbbb) + g(cccc + dddd)", "{}+ h(eeee + ffff) + k(gggg + hhhh)"]


def test_a_part_that_is_wider_than_a_line_breaks_inside_its_brackets():
    tex = r"y = f(aaaa + bbbb + cccc + dddd + eeee + ffff + gggg + hhhh + iiii + jjjj + kkkk)"
    assert lines_of(tex) == ["y = f(aaaa + bbbb + cccc + dddd + eeee + ffff", "{}+ gggg + hhhh + iiii + jjjj + kkkk)"]
    # \left and \right cannot be on two rows: the pair gets a fixed size first
    paired = r"y = \left( aaaa + bbbb + cccc + dddd + eeee + ffff + gggg + hhhh + \frac{i}{j} \right)"
    assert lines_of(paired) == [r"y = \Big( aaaa + bbbb + cccc + dddd + eeee + ffff", r"{}+ gggg + hhhh + \frac{i}{j} \Big)"]


def test_a_part_that_cannot_break_decides_the_width():
    word = r"\mathtt{an\_identifier\_that\_is\_much\_wider\_than\_any\_line\_of\_a\_phone}"
    lines, cost = mf.pack(mf.pieces(word + " + b + c"), em, 17.2, 16.2)
    assert [mf.render_line(x) for x in lines] == [word, "{}+ b + c"]    # it is alone on a line that is too narrow
    assert cost > mf.OVER_COST * (em(word) - 17.2)
    # the other lines may then be as wide as it is: the row below would break at 16.2 em, and it does not
    tail = "aaaa + bbbb + cccc + dddd + eeee + ffff + gggg"
    assert em(tail) > 16.2 and lines_of(word + r" \quad " + tail) == [word, tail]


def test_a_fraction_that_is_wider_than_a_line_gets_rows():
    piece = mf.pieces(FRACTION)[1]
    new = mf.stack_fraction(piece, em, 16.2)
    assert mf.render_line([new]) == (r"{}= \frac{\begin{gathered} aaaa + bbbb + cccc + dddd + eeee + ffff \\ "
                                     r"{}+ gggg + hhhh + iiii \end{gathered}}{k \times m}")
    assert em(mf.render_line([new])) <= 16.2 < em(mf.render_line([piece]))
    assert lines_of(FRACTION) == ["t " + mf.render_line([new])[2:]]
    assert mf.stack_fraction(mf.pieces(r"t = a + b")[1], em, 16.2) is None             # no fraction
    assert mf.stack_fraction(mf.pieces(r"t = \frac{a}{b}")[1], em, 16.2) is None       # nothing to break


def test_long_rows_break_in_two_columns_or_as_plain_lines():
    env, rows, _ = mf.structure(ALIGNED)
    columns, _ = mf.break_rows(env, rows, em, columns=True)
    assert [(r.cells, r.indent) for r in columns] == [
        ([r"\text{first}", "= aaaa + bbbb + cccc + dddd + eeee"], 0), (["", "{}+ ffff + gggg + hhhh"], 1),
        (["", r"\text{a note on it}"], 1), ([r"\text{second}", "= k"], 0)]
    plain, _ = mf.break_rows(env, rows, em, columns=False)
    assert [(r.cells, r.indent) for r in plain] == [
        ([r"\text{first} = aaaa + bbbb + cccc + dddd + eeee"], 0), (["{}+ ffff + gggg + hhhh"], 1),
        ([r"\text{a note on it}"], 1), ([r"\text{second} = k"], 0)]
    assert mf.render("lines", plain).startswith("\\begin{array}{l}\n") and mf.render("aligned", columns).startswith("\\begin{aligned}")
    # two columns need an aligned environment with left cells, and room beside the widest of them
    assert mf.break_rows(None, mf.structure(LONG)[1], em, columns=True) is None
    wide_left = mf.structure(r"\begin{aligned} \text{a very long name of a quantity} &= b \end{aligned}")
    assert mf.break_rows(wide_left[0], wide_left[1], em, columns=True) is None
    assert mf.break_rows(env, rows, lambda s: None, columns=False) is None     # a width is missing


# ------------------------------------------------------------------ the choice

def test_the_authors_layout_wins_when_it_fits_and_the_cheapest_breaks_win_otherwise():
    L = mf.Layout
    assert mf.choose([L("author", "a", 0, 12.0), L("rows", "b", 0, 10.0)]).name == "author"
    assert mf.choose([L("author", "a", 0, 25.0), L("rows", "b", 0, 17.0), L("columns", "c", 11.0, 16.0)]).name == "rows"
    assert mf.choose([L("author", "a", 0, 25.0), L("columns", "c", 31.0, 16.0), L("lines", "d", 30.0, 15.0)]).name == "lines"
    assert mf.choose([L("author", "a", 0, 25.0), L("columns", "c", 30.0, 16.0), L("lines", "d", 30.0, 15.0)]).name == "columns"
    # nothing fits: the narrowest, or the cheaper of two that are equally narrow
    assert mf.choose([L("author", "a", 0, 25.0), L("columns", "c", 11.0, 23.0), L("lines", "d", 30.0, 20.8)]).name == "lines"
    assert mf.choose([L("author", "a", 0, 25.0), L("columns", "c", 11.0, 21.0), L("lines", "d", 30.0, 20.8)]).name == "columns"
    assert mf.choose([L("author", "a", 0, None), L("rows", "b", 0, 10.0)]).name == "author"     # not measured


def test_fit_keeps_what_fits_and_lays_out_the_rest_with_a_few_measurements():
    calls: list[list[str]] = []

    def counted(texs):
        calls.append(list(texs))
        return measure(texs)

    out = mf.fit([ALIGNED, LONG, SHORT, LONG], counted)
    assert [name for name, _, _ in out] == ["columns", "lines", "author", "lines"]
    assert out[2] == ("author", SHORT, em(SHORT)) and out[1] == out[3]
    assert out[1][1] == "\\begin{array}{l}\ny = aaaa + bbbb + cccc + dddd + eeee + ffff \\\\\n\\quad {}+ gggg + hhhh + iiii + jjjj\n\\end{array}"
    assert out[0][1] == ("\\begin{aligned}\n\\text{first} & = aaaa + bbbb + cccc + dddd + eeee \\\\\n"
                         " & \\quad {}+ ffff + gggg + hhhh \\\\\n & \\quad \\text{a note on it} \\\\\n\\text{second} & = k\n\\end{aligned}")
    for name, tex, width in out:
        assert width == em(tex) and width <= mf.PAGE_EM
    assert len(calls) <= 2 + mf.ROUNDS                                  # the formulas, the parts, the layouts
    asked = [t for call in calls for t in call]
    assert len(asked) == len(set(asked))                                # nothing is measured twice


def test_fit_leaves_a_formula_that_has_no_width():
    assert mf.fit([LONG], lambda texs: [None] * len(texs)) == [("author", LONG, None)]


# ------------------------------------------------------------------ the document

def test_the_wrapper_scales_the_font_to_the_page():
    block = mf.wrap("x", 12.0)
    assert block["t"] == "Div" and block["c"][0] == ["", ["eq"], []]
    inner = block["c"][1][0]
    assert inner["c"][0] == ["", ["eq-fit"], [["style", "font-size: 100%; font-size: clamp(0.5em, calc(100cqw / 13.0), 1em);"]]]
    assert inner["c"][1] == [{"t": "Para", "c": [{"t": "Math", "c": [{"t": "DisplayMath"}, "x"]}]}]
    style = lambda width: mf.wrap("x", width)["c"][1][0]["c"][0][2][0][1]
    assert style(19.0) == "font-size: 94%; font-size: clamp(0.5em, calc(100cqw / 20.5), 1em);"
    assert style(60.0).startswith("font-size: 50%;")                    # never below half the size of the text
    assert mf.wrap("x", None) == {"t": "Para", "c": [{"t": "Math", "c": [{"t": "DisplayMath"}, "x"]}]}


def test_the_rows_of_a_display_formula_get_display_style():
    table = "<mtable><mtr><mtd><mfrac><mi>a</mi><mi>b</mi></mfrac></mtd></mtr></mtable>"
    block = f'<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics>{table}<annotation>a</annotation></semantics></math></p>'
    inline = f'<p><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics>{table}</semantics></math></p>'
    nested = '<p><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>x</mi>' + table + "</mrow></semantics></math></p>"
    text, changed = mf.display_rows(block + inline + nested)
    assert changed == 1
    assert text == block.replace("<mtable>", '<mtable displaystyle="true">') + inline + nested
    assert mf.display_rows(text) == (text, 0)                           # a second run changes nothing


def test_transform_reaches_every_display_formula_and_counts():
    def math(tex, kind="DisplayMath"):
        return {"t": "Math", "c": [{"t": kind}, tex]}

    word = {"t": "Str", "c": "so"}
    blocks = [
        {"t": "Para", "c": [word, {"t": "SoftBreak"}, math(LONG), {"t": "SoftBreak"}, word, math("x", "InlineMath")]},
        {"t": "BulletList", "c": [[{"t": "Para", "c": [math(SHORT)]}]]},
        {"t": "BlockQuote", "c": [{"t": "Para", "c": [math(ALIGNED)]}]},
        {"t": "Para", "c": [word]},
    ]
    stats: dict = {}
    out = mf.transform(blocks, measure, stats)
    assert [b["t"] for b in out] == ["Para", "Div", "Para", "BulletList", "BlockQuote", "Para"]
    assert out[0]["c"] == [word] and out[2]["c"] == [word, math("x", "InlineMath")]     # the text around the formula
    laid_out = out[1]["c"][1][0]["c"][1][0]["c"][0]["c"][1]
    assert laid_out.startswith("\\begin{array}{l}") and out[1]["c"][0][1] == ["eq"]
    assert out[3]["c"][0][0]["c"][1][0]["c"][1][0]["c"][0]["c"][1] == SHORT             # in a list: wrapped, unchanged
    assert out[4]["c"][0]["c"][1][0]["c"][1][0]["c"][0]["c"][1].startswith("\\begin{aligned}")
    assert stats == {"formulas": 3, "formulas_laid_out": 2, "formula_widest": 16.6, "formulas_inline": 1}
    assert mf.transform([{"t": "Para", "c": [word]}], measure) == [{"t": "Para", "c": [word]}]


# ------------------------------------------------------------------ a formula in a line of text

def parts(tex: str) -> list[tuple[str, str]]:
    """inline_parts with the gaps made visible: | for the zero-width space, __ for the em space."""
    return [(gap.replace(mf.ZERO_WIDTH_SPACE, "|").replace(mf.EM_SPACE, "__"), part) for gap, part in mf.inline_parts(tex)]


def inline(tex: str) -> dict:
    return {"t": "Math", "c": [{"t": "InlineMath"}, tex]}


def text(s: str) -> dict:
    return {"t": "Str", "c": s}


SPACE = {"t": "Space"}
WIDE = r"\text{hit rate} = \text{cached tokens} \div \text{prompt tokens}"            # 20.5 em for the stand-in
MIDDLE = r"aaaa + bbbb = cccc"                                                        # 8 em: wide only for a cell


def keep(*inlines: dict) -> dict:
    return {"t": "Span", "c": [["", ["keep"], []], list(inlines)]}


def test_a_formula_of_running_text_is_cut_where_tex_may_break_it():
    # after a relation, after a binary operator, after a comma: the operator ends its part, as at the end of a line
    assert parts(r"a = b + c \times d") == [("", "a ="), ("|", "b +"), ("|", r"c \times"), ("|", "d")]
    assert parts(r"f(x, y) \le 1{,}000") == [("", "f(x,"), ("|", r"y) \le"), ("|", "1{,}000")]
    assert parts(r"s \mathrel{/}= 2") == [("", r"s \mathrel{/}="), ("|", "2")]
    # a sign is no operator; braces and \left ... \right hold their content together
    assert parts(r"y = -x") == [("", "y ="), ("|", "-x")]
    assert parts(r"-\text{presence} \times x") == [("", r"-\text{presence} \times"), ("|", "x")]
    assert parts(r"\frac{a + b}{c} = \left( d + e \right) \cdot f") == [("", r"\frac{a + b}{c} ="), ("|", r"\left( d + e \right) \cdot"), ("|", "f")]
    assert parts(r"\sum_{i=1}^{n} x_i = 1") == [("", r"\sum_{i=1}^{n} x_i ="), ("|", "1")]
    # the words of a \text{} are parts with a space between them; an author's \quad is an em space
    assert parts(WIDE) == [("", r"\text{hit}"), (" ", r"\text{rate} ="), ("|", r"\text{cached}"), (" ", r"\text{tokens} \div"),
                           ("|", r"\text{prompt}"), (" ", r"\text{tokens}")]
    assert parts(r"\operatorname{name}(\text{block } i)") == [("", r"\operatorname{name}(\text{block}"), (" ", "i)")]
    assert parts(r"a = b \quad c \le d") == [("", "a ="), ("|", "b"), ("__", r"c \le"), ("|", "d")]
    assert parts("x") == [("", "x")]


def test_only_a_formula_that_is_wider_than_the_limit_is_cut():
    calls: list[list[str]] = []

    def counted(texs):
        calls.append(list(texs))
        return measure(texs)

    assert em(WIDE) > mf.INLINE_EM > em(MIDDLE) > mf.CELL_EM > em(SHORT)
    found = mf.split_inline([WIDE, MIDDLE, SHORT, WIDE], counted)
    assert list(found) == [WIDE] and found[WIDE] == mf.inline_parts(WIDE)
    assert calls == [[WIDE, MIDDLE, SHORT]]                                 # one measurement, each formula once
    assert list(mf.split_inline([WIDE, MIDDLE, SHORT], measure, mf.CELL_EM)) == [WIDE, MIDDLE]
    unbreakable = r"\mathtt{" + "a" * 40 + "}"
    assert em(unbreakable) > mf.INLINE_EM and mf.split_inline([unbreakable], measure) == {}
    assert mf.split_inline([WIDE], lambda texs: [None]) == {} and mf.split_inline([], measure) == {}


def test_a_formula_stays_with_the_bracket_before_it_and_the_punctuation_after_it():
    stats: dict = {}
    line = [text("so"), SPACE, text("("), inline("x"), text(")."), SPACE, inline("d"), text("-dimensional"), SPACE,
            text("top-"), inline("k"), SPACE, inline("y"), SPACE, text("word("), inline("z"), text("),and"), SPACE,
            {"t": "Strong", "c": [inline("q"), text(":")]}, SPACE, inline("a"), text(mf.ZERO_WIDTH_SPACE), inline("b"), text(",")]
    assert mf.keep_together(line, stats) == [
        text("so"), SPACE, keep(text("("), inline("x"), text(").")), SPACE, keep(inline("d"), text("-dimensional")), SPACE,
        keep(text("top-"), inline("k")), SPACE, inline("y"), SPACE, text("word"), keep(text("("), inline("z"), text("),")), text("and"), SPACE,
        {"t": "Strong", "c": [keep(inline("q"), text(":"))]}, SPACE, inline("a"), text(mf.ZERO_WIDTH_SPACE), keep(inline("b"), text(","))]
    assert stats == {"formulas_inline_kept": 6}
    # a long word that a hyphen joins to the formula is free to wrap; a display formula is no part of a line
    long_word = [inline("k"), text("-" + "a" * mf.ATTACHED)]
    assert mf.keep_together(list(long_word)) == long_word
    display = [{"t": "Math", "c": [{"t": "DisplayMath"}, "x"]}, text(",")]
    assert mf.keep_together(list(display)) == display


def test_transform_cuts_wide_formulas_of_running_text_also_in_cells_and_in_bold_text():
    def cell(*inlines):
        return [["", [], []], {"t": "AlignDefault"}, 1, 1, [{"t": "Plain", "c": list(inlines)}]]

    def row(*cells):
        return [["", [], []], list(cells)]

    table = {"t": "Table", "c": [["", [], []], [None, []], [[{"t": "AlignDefault"}, {"t": "ColWidthDefault"}]] * 2,
                                 [["", [], []], [row(cell(text("Term")), cell(text("Meaning")))]],
                                 [[["", [], []], 0, [], [row(cell(inline(SHORT)), cell(inline(MIDDLE), text(".")))]]],
                                 [["", [], []], []]]}
    blocks = [{"t": "Para", "c": [text("Thus"), SPACE, inline(WIDE), text(","), SPACE, {"t": "Strong", "c": [inline(WIDE)]}, SPACE, inline(MIDDLE)]}, table]
    stats: dict = {}
    seen: list[list[str]] = []

    def inline_width(texs):
        seen.append(list(texs))
        return measure(texs)

    out = mf.transform(blocks, lambda texs: pytest.fail("no display formula to measure"), stats, measure_inline=inline_width)
    assert seen == [[WIDE, MIDDLE], [SHORT, MIDDLE]]                        # the running text, then the cells
    gap = text(mf.ZERO_WIDTH_SPACE)
    cut = [inline(r"\text{hit}"), SPACE, inline(r"\text{rate} ="), gap, inline(r"\text{cached}"), SPACE, inline(r"\text{tokens} \div"), gap,
           inline(r"\text{prompt}"), SPACE]
    last = inline(r"\text{tokens}")
    assert out[0]["c"] == [text("Thus"), SPACE] + cut + [keep(last, text(",")), SPACE, {"t": "Strong", "c": cut + [last]}, SPACE, inline(MIDDLE)]
    body = out[1]["c"][4][0][3][0][1]
    assert body[0][4] == [{"t": "Plain", "c": [inline(SHORT)]}]              # narrow enough for a cell
    assert body[1][4] == [{"t": "Plain", "c": [inline("aaaa +"), gap, inline("bbbb ="), gap, keep(inline("cccc"), text("."))]}]
    assert stats == {"formulas_inline": 5, "formulas_inline_split": 3, "formulas_inline_kept": 2}


def test_an_operator_that_has_only_text_beside_it_keeps_its_space():
    word = '<mtext mathvariant="normal">%s</mtext>'
    one = "<mrow>" + word % "peak" + "<mo>×</mo></mrow>"                                        # the end of a part
    two = '<mtd columnalign="left" style="text-align: left"><mspace width="1.0em"></mspace><mrow></mrow><mo>+</mo>' + word % "from cohort" + "</mtd>"
    three = "<mrow>" + word % "hits" + "<mo>−</mo>" + word % "false hits" + "</mrow>"
    four = "<mtd><mo>=</mo>" + word % "latency" + "</mtd>"                                       # a relation starts the row
    same = ["<mrow><mo>−</mo>" + word % "presence" + "</mrow>",                                  # a sign
            "<mrow>" + word % "peak" + "<mo>×</mo><mn>2</mn></mrow>",                            # not only text beside it
            "<mrow>" + word % "a" + "<mo>×</mo>" + word % "b" + "<mo>×</mo>" + word % "c" + "</mrow>",    # two operators
            "<mrow>" + word % "bandwidth" + '<mo stretchy="false" form="postfix">)</mo></mrow>',  # a bracket has no space
            "<mrow><mo>=</mo><mn>2</mn></mrow>"]
    page = "<p>" + one + two + three + four + "".join(same) + "</p>"
    out, changed = mf.operator_space(page)
    assert changed == 4
    assert out == "<p>" + one.replace("<mo>", "<mi></mi><mo>") + two.replace("<mo>", "<mi></mi><mo>") + three.replace("<mo>", "<mi></mi><mo>") + \
        four.replace("<mo>", "<mi></mi><mo>") + "".join(same) + "</p>"
    assert mf.operator_space(out) == (out, 0)                               # a second run changes nothing
    block = '<math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mtable><mtr>' + four + "</mtr></mtable></semantics></math>"
    assert mf.for_readers(block) == (block.replace("<mtable>", '<mtable displaystyle="true">').replace("<mo>", "<mi></mi><mo>"), 2)


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc (the book builder's own prerequisite)")
def test_with_pandoc_every_layout_becomes_mathml():
    paired = r"y = \left( aaaa + bbbb + cccc + dddd + eeee + ffff + gggg + hhhh + \frac{i}{j} \right)"
    texs = [tex for _, tex, _ in mf.fit([ALIGNED, LONG, FRACTION, paired, SHORT], measure)]
    assert sum("\\begin{array}{l}" in t for t in texs) == 3 and "\\begin{gathered}" in texs[2] and "\\Big(" in texs[3]
    blocks = [{"t": "Para", "c": [{"t": "Math", "c": [{"t": "DisplayMath"}, t]}]} for t in texs]
    version = json.loads(subprocess.run(["pandoc", "--to", "json"], input="x", capture_output=True, text=True).stdout)["pandoc-api-version"]
    doc = {"pandoc-api-version": version, "meta": {}, "blocks": blocks}
    r = subprocess.run(["pandoc", "--from", "json", "--to", "html5", "--mathml"], input=json.dumps(doc), capture_output=True, text=True)
    assert r.returncode == 0 and "WARNING" not in r.stderr, r.stderr      # pandoc could convert every formula
    assert r.stdout.count("<math ") == len(texs) and "\\begin" not in re.sub(r"<annotation.*?</annotation>", "", r.stdout, flags=re.S)
    text, changed = mf.display_rows(r.stdout)
    assert changed == 4                                                 # every one that is an environment
    assert text.count('<mtable displaystyle="true">') == 4 and text.count("<mtable>") == 1      # the rows of the fraction


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc (the book builder's own prerequisite)")
def test_with_pandoc_the_parts_of_a_formula_are_formulas_that_a_line_may_break_between():
    blocks = mf.transform([{"t": "Para", "c": [text("Thus"), SPACE, inline(WIDE), text(".")]}], measure)
    version = json.loads(subprocess.run(["pandoc", "--to", "json"], input="x", capture_output=True, text=True).stdout)["pandoc-api-version"]
    doc = {"pandoc-api-version": version, "meta": {}, "blocks": blocks}
    r = subprocess.run(["pandoc", "--from", "json", "--to", "html5", "--mathml"], input=json.dumps(doc), capture_output=True, text=True)
    assert r.returncode == 0 and "WARNING" not in r.stderr, r.stderr
    html = re.sub(r"<annotation.*?</annotation>", "", r.stdout, flags=re.S)
    assert html.count("<math ") == 6 and html.count("</math>" + mf.ZERO_WIDTH_SPACE + "<math ") == 2
    assert re.search(r'<span\s+class="keep"><math\b[^>]*>.*?</math>\.</span></p>', html, re.S)   # the last part and the full stop
    fixed, changed = mf.operator_space(html)
    assert changed == 2                                                 # "rate =" and "tokens ÷": text, then the operator
    assert fixed.count("</mtext><mi></mi><mo>") == 2
