"""tools/book/table_cards.py: which tables of the book stay tables on a phone page, and what a card holds.

The tests build pandoc's JSON form of a table by hand, so they need no pandoc; the last one runs pandoc when it is
installed. Standard library and pytest.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("table_cards", ROOT / "tools" / "book" / "table_cards.py")
tc = importlib.util.module_from_spec(SPEC)
sys.modules["table_cards"] = tc
SPEC.loader.exec_module(tc)

ATTR = ["", [], []]


def inlines(text: str) -> list:
    """Words as Str and Space; a `word` in backticks as Code; a $word$ as inline Math."""
    out: list = []
    for i, word in enumerate(text.split(" ")):
        if i:
            out.append({"t": "Space"})
        if len(word) > 2 and word[0] == word[-1] == "`":
            out.append({"t": "Code", "c": [ATTR, word[1:-1]]})
        elif len(word) > 2 and word[0] == word[-1] == "$":
            out.append({"t": "Math", "c": [{"t": "InlineMath"}, word[1:-1]]})
        else:
            out.append({"t": "Str", "c": word})
    return out


def cell(text: str, colspan: int = 1) -> list:
    blocks = [{"t": "Plain", "c": inlines(text)}] if text else []
    return [ATTR, {"t": "AlignDefault"}, 1, colspan, blocks]


def table(header: list[str], rows: list[list[str]]) -> dict:
    def row(cells: list) -> list:
        return [ATTR, [c if isinstance(c, list) else cell(c) for c in cells]]

    colspecs = [[{"t": "AlignDefault"}, {"t": "ColWidthDefault"}] for _ in header]
    return {"t": "Table", "c": [ATTR, [None, []], colspecs, [ATTR, [row(header)]],
                                [[ATTR, 0, [], [row(r) for r in rows]]], [ATTR, []]]}


SENTENCE = "The gateway drops requests with a priority below zero first and the page names no gate for it"

ROUTERS = table(["Router", "Hit rate", "TTFT p95"],
                [["round-robin", "0.52", "4.35 s"], ["power-of-two", "0.51", "3.38 s"], ["prefix-aware", "0.93", "0.61 s"]])
GLOSSARY = table(["Term", "Meaning"], [["Endpoint picker", SENTENCE + ". " + SENTENCE], ["Pool", SENTENCE]])
CLOUD_MAP = table(["Concept (section)", "On Google Cloud", "Stage", "In this repository"],
                  [["Routing signals and the endpoint picker", SENTENCE, "GA. Predicted latency-based routing: Preview.",
                    "`deploy/gke` on the cluster of `deploy/gcp/terraform`"],
                   ["Flow control and priorities", SENTENCE, "", "priorities with the gate off in `deploy/gke`"]])
COSTS = table(["Configuration", "Batch", "ITL", "tok/s", "Per user", "at 100%", "at 60%"],
              [["H100 on demand, bf16", "68", "9.93 ms", "6,847", "101", "$0.446", "$0.744"],
               ["H100 Spot, bf16", "68", "9.93 ms", "6,847", "101", "$0.150", "$0.250"]])


def kinds(block: dict) -> list[str]:
    return block["c"][0][1]


# ------------------------------------------------------------------ the measure

def test_a_cell_is_measured_in_average_letters():
    assert tc.measure([{"t": "Plain", "c": inlines("abcd ef")}]) == (7.0, 4.0)
    # a capital letter or a digit is wider than the average letter
    assert tc.measure([{"t": "Plain", "c": inlines("ABCD")}]) == (4 * tc.WIDE, 4 * tc.WIDE)
    assert tc.measure([{"t": "Plain", "c": inlines("2026")}])[0] == 4 * tc.WIDE
    assert tc.measure([]) == (0.0, 0.0)


def test_a_line_may_break_after_a_hyphen_that_a_letter_follows():
    line, run = tc.measure([{"t": "Plain", "c": inlines("latency-based")}])
    assert line == 13.0 and run == 8.0                     # "latency-" and "based"
    assert tc.measure([{"t": "Plain", "c": inlines("pre-1.0")}])[1] > 7.0      # no break before a digit
    assert tc.measure([{"t": "Plain", "c": inlines("prefill/decode")}])[1] == 14.0    # none after a slash


def test_inline_code_may_break_anywhere_and_a_formula_may_not():
    path = "`deploy/gcp/terraform/variables.tf`"
    line, run = tc.measure([{"t": "Plain", "c": inlines(path)}])
    assert line == len(path) - 2 and run <= 1.0
    assert tc.math_chars(r"\frac{a}{b} \times \text{tokens}") == 10     # one for each command, a, b, "tokens"
    line, run = tc.measure([{"t": "Plain", "c": inlines(r"$\Theta(N^2d^2/M)$")}])
    assert line == run == tc.math_chars(r"\Theta(N^2d^2/M)")
    # a line break in a cell ends the line
    br = [{"t": "Plain", "c": inlines("one two") + [{"t": "RawInline", "c": ["html", "<br>"]}] + inlines("three")}]
    assert tc.measure(br)[0] == 7.0


# ------------------------------------------------------------------ table or cards

def test_short_and_two_column_tables_stay_tables():
    assert tc.decide(ROUTERS) == "table"
    assert tc.decide(GLOSSARY) == "table"      # the long column keeps most of the page


def test_a_table_that_cannot_fit_becomes_cards():
    assert tc.decide(CLOUD_MAP) == "cards"     # four columns of prose
    assert tc.decide(COSTS) == "cards"         # seven columns: the words alone are wider than the page


def test_the_code_of_a_cell_does_not_force_cards_but_a_long_word_does():
    with_code = table(["File", "What it does"], [["`deploy/gcp/terraform/variables.tf`", "the defaults of the cluster"]])
    with_word = table(["File", "What it does"], [["deploy/gcp/terraform/variables.tf.and.a.longer.name", "the defaults"]])
    assert tc.decide(with_code) == "table"
    assert tc.decide(with_word) == "cards"


def test_plan_follows_the_automatic_table_layout():
    room = tc.PAGE_CHARS * tc.MARGIN - tc.COLUMN_OVERHEAD * 3
    assert tc.plan([(10, 10), (10, 10), (10, 10)]) == "table"                  # fits without a wrap
    assert tc.plan([(10, room / 3 + 1)] * 3) == "cards"                        # the unbreakable runs do not fit
    assert tc.plan([(8, 8), (8, 8), (200, 12)]) == "table"                     # one prose column, wide enough
    assert tc.plan([(8, 8), (200, 12), (200, 12)]) == "cards"                  # two prose columns, each too narrow
    assert tc.plan([(300, 12)]) == "table"                                     # one column is not a table to lay out


def test_a_table_with_a_span_is_left_alone():
    spanned = table(["A", "B", "C", "D"], [[cell(SENTENCE, colspan=2), SENTENCE, SENTENCE, SENTENCE]])
    assert tc.decide(spanned) == "table"
    assert tc.transform([spanned])[0]["t"] == "Table"


# ------------------------------------------------------------------ the cards

def test_a_card_has_a_title_and_one_labelled_line_for_each_filled_cell():
    cards = tc.to_cards(CLOUD_MAP)
    assert cards["t"] == "Div" and kinds(cards) == ["cards"]
    first, second = cards["c"][1]
    assert kinds(first) == ["card"]
    title, on_cloud, stage, repo = first["c"][1]
    assert kinds(title) == ["card-title"]
    assert title["c"][1][0]["c"][0]["t"] == "Strong"
    assert tc.text_of(title["c"][1]) == "Routing signals and the endpoint picker"
    for field, label in ((on_cloud, "On Google Cloud:"), (stage, "Stage:"), (repo, "In this repository:")):
        assert field["t"] == "Para"
        lead = field["c"][0]
        assert lead["t"] == "Span" and lead["c"][0][1] == ["card-label"]
        assert tc.text_of([{"t": "Plain", "c": lead["c"][1]}]) == label
    assert tc.text_of([repo]).endswith("deploy/gke on the cluster of deploy/gcp/terraform")
    assert len(second["c"][1]) == 3            # the empty Stage cell gives no line


def test_card_titles_and_labels_for_the_awkward_cases():
    steps = table(["Step", "What happens?", "Why it matters for the reader of this page"],
                  [["1", SENTENCE, SENTENCE], [SENTENCE, SENTENCE, SENTENCE]])
    assert tc.decide(steps) == "cards"
    one, two = tc.to_cards(steps)["c"][1]
    assert tc.text_of(one["c"][1][0]["c"][1]) == "Step 1"              # a short key gets its heading
    assert tc.text_of([one["c"][1][1]]).startswith("What happens? The")    # no colon after a question mark
    # a first cell that is a sentence is a labelled line like the others, not a title
    assert kinds(two["c"][1][0]) != ["card-title"] if two["c"][1][0]["t"] == "Div" else True
    assert tc.text_of([two["c"][1][0]]).startswith("Step: The gateway")


def test_transform_reaches_tables_inside_other_blocks_and_counts():
    doc = [
        json.loads(json.dumps(ROUTERS)),
        {"t": "BlockQuote", "c": [json.loads(json.dumps(CLOUD_MAP))]},
        {"t": "BulletList", "c": [[json.loads(json.dumps(COSTS))]]},
        {"t": "OrderedList", "c": [[1, {"t": "Decimal"}, {"t": "Period"}], [[json.loads(json.dumps(GLOSSARY))]]]},
        {"t": "Div", "c": [ATTR, [json.loads(json.dumps(CLOUD_MAP))]]},
        {"t": "Para", "c": inlines("no table here")},
    ]
    stats: dict = {}
    out = tc.transform(doc, stats)
    assert stats == {"tables": 5, "cards": 3}
    assert out[0]["t"] == "Table"
    assert out[1]["c"][0]["t"] == "Div" and kinds(out[1]["c"][0]) == ["cards"]
    assert kinds(out[2]["c"][0][0]) == ["cards"]
    assert out[3]["c"][1][0][0]["t"] == "Table"
    assert kinds(out[4]["c"][1][0]) == ["cards"]
    assert out[5]["t"] == "Para"


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc (the book builder's own prerequisite)")
def test_with_pandoc_a_wide_table_is_written_as_cards():
    md = "\n".join([
        "| Concept | On Google Cloud | Stage | In this repository |",
        "|---|---|---|---|",
        f"| Routing signals | {SENTENCE} | GA, 2026-11-05 | `deploy/gke` on the cluster of `deploy/gcp/terraform` |",
        "",
        "| Router | Hit rate |",
        "|---|---|",
        "| round-robin | 0.52 |",
        "",
    ])
    read = subprocess.run(["pandoc", "--from", "gfm", "--to", "json"], input=md, capture_output=True, text=True, check=True)
    doc = json.loads(read.stdout)
    stats: dict = {}
    doc["blocks"] = tc.transform(doc["blocks"], stats)
    assert stats == {"tables": 2, "cards": 1}
    html = subprocess.run(["pandoc", "--from", "json", "--to", "html"], input=json.dumps(doc), capture_output=True,
                          text=True, check=True).stdout
    assert html.count('<div class="card">') == 1 and html.count("<table") == 1
    assert '<span class="card-label"><strong>On Google Cloud:</strong></span>' in html
    assert "<strong>Routing signals</strong>" in html and "<code>deploy/gke</code>" in html
