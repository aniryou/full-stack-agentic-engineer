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
a phone can show it (`table_cards.py`):

- a table that a phone page cannot show becomes cards, one for each row: the first cell is the title of the card and
  every other cell a line "column heading: content". An e-book reader does not scroll a table sideways; it cuts off
  what is wider than the page. The rule estimates, from the text of the cells, how a browser's automatic table
  layout shares a page of about 340 px (fifty letters of table text) between the columns. A table stays a table when
  the longest unbreakable word of every column has room in nine tenths of the page and no column gets so narrow that
  its longest cell needs more than five lines. `tools/ci/tests/test_book_tables.py` holds the rule;
- `book.css` lets inline code break anywhere and lets a long link wrap, so neither pushes a line past the page edge.

The build log prints the count (the Apple edition of 2026-12-30: 251 of 360 tables as cards; the 109 that stay have
two to five columns and fit a 340 px page in a wide serif face, measured in headless Chromium, not in Apple Books).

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
