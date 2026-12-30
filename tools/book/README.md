# tools/book — the primers as an e-book

`build_book.py` turns the primer-like documents of the repository into one book for offline reading: *The LLM Serving
Stack, from GPUs to Agents* (32 chapters in nine parts, about 366k words, every figure). Notebooks, exercises, labs,
READMEs and code stay out; a link to one of them becomes plain text, a link to another primer becomes a link inside
the book.

Two editions come out of the same chapters:

| Edition | File | For | Figures | Formulas |
|---|---|---|---|---|
| Apple | `the-llm-serving-stack-from-gpus-to-agents.epub` | Apple Books and every EPUB 3 reader | the SVG files as they are; Mermaid diagrams rendered to PNG | MathML |
| Kindle | `…-kindle.epub` and, with Calibre, `…-kindle.azw3` | Send to Kindle (the EPUB) or a Kindle over USB (the AZW3) | every figure a PNG on a light background, for e-ink | text where simple, PNG images otherwise (Kindle renders no MathML) |

```bash
# prerequisites: pandoc 3, node with playwright and mermaid on NODE_PATH (tools/orchestration/render_figures.js says
# how), matplotlib for the Kindle formulas, ebook-convert (Calibre) for the AZW3, epubcheck (pip) to validate
python3 tools/book/build_book.py                      # both editions into build/book/ (gitignored)
python3 tools/book/build_book.py --edition apple      # one edition
python3 tools/book/build_book.py --no-azw3 --no-check # without Calibre and epubcheck
```

What the builder does to each chapter before pandoc sees it (`Build.process_chapter`):

- the H1 becomes the chapter heading under a part heading, every other heading moves one level down, and every
  heading gets a stable id (`ch07-3-why-sparsity`) built from GitHub's anchor of its text, so that the primers'
  cross-links (`../PRIMER.md#3-why-sparsity`) resolve inside the book;
- a link to a notebook, a lab, a README or a source file becomes its text; a web link stays (it needs a connection);
- a Mermaid block becomes a PNG rendered by `tools/orchestration/render_figures.js`, with the figure's caption as alt
  text; an SVG figure is copied (Apple) or rendered to PNG with the house palette swapped for a light one (Kindle,
  `LIGHT_PALETTE`); `svg2png.js` renders many SVGs in one browser;
- a token that looks like an HTML tag but is prose (a quoted `</think>`, a `<pid>` placeholder) is escaped, a bare
  price pair (`$0.70/hr … $5`) is kept from being read as a formula, `\tfrac` becomes `\frac` (the EPUB schema
  rejects the MathML that texmath writes for it);
- in the Kindle edition a formula becomes text (`tex_to_html`: italic variables, sub- and superscripts, Unicode
  symbols, upright `\text{}`) when the transliteration is faithful, else a PNG from matplotlib's mathtext
  (`MathRenderer`); an `aligned` environment becomes one image per row; what mathtext rejects stays as TeX in code.

Pandoc then runs twice, and between the runs the builder changes the book in pandoc's JSON form, so that a page of
a phone can show it (`table_cards.py` and, for the Apple edition, `math_fit.py`, which has its own section below):

- a table that a phone page cannot show becomes cards, one for each row: the first cell is the title of the card and
  every other cell a line "column heading: content". An e-book reader does not scroll a table sideways; it cuts off
  what is wider than the page. The rule estimates, from the text of the cells, how a browser's automatic table
  layout shares a page of about 340 px (fifty letters of table text) between the columns. A table stays a table when
  the longest unbreakable word of every column has room in nine tenths of the page and no column gets so narrow that
  its longest cell needs more than five lines. `tools/ci/tests/test_book_tables.py` holds the rule;
- `book.css` lets inline code break anywhere and lets a long link wrap, so neither pushes a line past the page edge.

The build log prints the count (the Apple edition of 2026-12-30: 251 of 360 tables as cards; the 109 that stay have
two to five columns and fit a 340 px page in a wide serif face, measured in headless Chromium, not in Apple Books).

**Formulas (Apple edition).** MathML does not break a line, and a reader application does not scroll a formula
sideways: what is wider than the page is cut off. The primers write their formulas for the wide column of the site.
`math_fit.py` fits them to a phone page of 20 em (340 px at a 17 px font):

- A display formula that is wider than 18.5 em is laid out again, in steps that change more and more. First the
  annotation column of an `aligned` environment (`&& \text{...}`) and the parts that a `\qquad` separates get rows
  of their own. Then a row that is still too wide breaks into lines, and the rest continues on an indented row. A
  line breaks after a comma or a `\quad`, before a relation or a binary operator, or at a space of `\text{}`,
  outside every bracket where that is possible. Only a part that no line can hold breaks inside its brackets, and a
  fraction that is wider than a line gets its numerator or its denominator on several rows. The breaks are the best
  ones for a cost (the number of lines, then the place of each break, then lines of unequal length), not the first
  ones that fit. The author's layout stays when it fits.
- Every display formula is in a container that scales its font to the page: `clamp()` with container query units,
  and a fixed percentage for a reader application that does not know them. On the 20 em page, only a formula that is
  still wider than 18.5 em gets smaller. On a narrower page or with a larger font more formulas do, and none is cut
  off.
- A formula in a line of text that is wider than 12 em (6 em in a cell of a table) becomes several formulas, cut
  where TeX may break a formula of running text: after a relation, a binary operator or a comma, and between the
  words of a `\text{}`. The line breaks between them, and only where it has to.
- A formula stays on one line with the bracket before it and the punctuation after it (`span.keep`; the site has the
  same rule in `site/javascripts/tables.js`). A browser may break a line on each side of a formula, so a comma
  could start the next line.
- Two repairs of the MathML that pandoc writes, in the book and on the page where the widths are measured. The rows
  of a display formula get `displaystyle="true"`: LaTeX sets every row of `aligned` in display style, and a browser
  sets a fraction in a plain `mtable` smaller. An operator that has only text beside it gets an empty `<mi>` in
  front of it: a browser that follows MathML Core takes such a row for one operator and drops the space
  ("peak×bytes" for "peak × bytes"). The empty element has no width, so a browser without that rule shows the same
  as before.

The widths come from headless Chromium, which sets the MathML that pandoc writes (`mathwidth.js`), so this step
needs node and Playwright like the figures. `tools/ci/tests/test_book_math.py` holds the rules with a stand-in for
the browser.

The build log prints the counts. The Apple edition of 2026-12-30 has 109 display formulas. As pandoc writes them, 74
are wider than the 20 em page and the widest has 42 em. Now 81 are laid out again; 9 are still wider than 18.5 em
(the widest has 19.8 em) and get up to 10 % smaller on that page. Of the 1,842 formulas in a line of text, 78 are cut
into parts, 637 are joined to their punctuation, and 69 operators get their space back. Measured in headless
Chromium on the finished book, with the book's style sheet: no formula passes the edge of a page of 300, 340 or
400 px at 17 px, or of 340 px at 20 and 22 px, and no line starts with the punctuation of a formula. Before, 3
formulas of running text were wider than the 340 px page, and 8 had their punctuation on the next line. At 24 px
on 340 px, two formulas of running text pass the edge by 12 and 21 px.

What the measurement does not show. Nothing was opened in Apple Books (WebKit); the build container has only
Chromium, and no Georgia. Chromium sets the rows of a stacked numerator at the left, where the MathML asks for the
centre (it ignores `columnalign`). A formula in a heading is not cut (the book has none). A display formula that is
one long fraction or one long word of `\texttt{}` has no place to break; the container makes it smaller, down to
half the size of the text.

**The contents.** The contents of the reader application (pandoc's navigation document) list the parts, the
chapters and their sections: 478 entries. The book is split into one file for each of these entries (`CONTENTS_DEPTH`
in the script: pandoc's `--split-level` equals its `--toc-depth`), so an entry opens the start of a small file (the
largest has 52 kB) and never a place in the middle of a long one. After pandoc, `epub_nav.py` works on the finished
EPUB: it moves the id of every section to its heading, and a link to the first heading of a file loses its fragment
(`ch006.xhtml#id` becomes `ch006.xhtml`). The navigation document is not a page of the book, because 478 entries are
about 25 phone pages; the page "Contents" at the front lists the parts and the chapters, and each part page lists
its chapters. A link to a subsection keeps its fragment (54 links); its target is a heading in a small file.
`tools/ci/tests/test_book_nav.py` holds the rules.

Why: on 2026-12-30 the contents links of the Apple edition were reported not to work in Apple Books. Every link
resolved (EPUBCheck and the builder's own check). In that edition a chapter was one file of up to 340 kB, and each of
the 429 section entries pointed to a `<section>` element in the middle of such a file. The build container has no
Apple Books, so the cause is not confirmed. The build now gives a reader application the least to do: a contents
entry is a file, and an id is one line of text.

After pandoc and `epub_nav.py` the builder opens the EPUB and checks that every internal link resolves, that every
image exists and that every entry of the contents opens the start of a file. It runs EPUBCheck when the `epubcheck`
package is installed and stops on an error, and converts the Kindle EPUB with
`ebook-convert --output-profile kindle_pw3`.

The book's structure (parts, descriptions, chapter order) is the `BOOK` table at the top of the script; a new primer
is added there. The cover is drawn by `Build.cover` in the figures' house style.
