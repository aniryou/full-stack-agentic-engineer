"""tools/book/epub_nav.py: every entry of the book's contents opens the start of a file, and an id is on its heading.

The tests write small XHTML documents and a small EPUB archive by hand, so they need no pandoc; the last one runs
pandoc when it is installed, with the options that tools/book/build_book.py uses. Standard library and pytest.
"""
from __future__ import annotations

import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("epub_nav", ROOT / "tools" / "book" / "epub_nav.py")
nav = importlib.util.module_from_spec(SPEC)
sys.modules["epub_nav"] = nav
SPEC.loader.exec_module(nav)

PAGE = '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body epub:type="bodymatter">\n%s\n</body></html>'
CHAPTER = PAGE % ('<section id="ch01" class="level2">\n<h2>Chapter one</h2>\n<p>See <a href="ch002.xhtml#ch01-a">a</a>, '
                  '<a href="ch002.xhtml#ch01-a-deep">deep</a>, <a href="#ch01">here</a> and '
                  '<a href="https://example.org/x#y">the web</a>.</p>\n</section>')
SECTION = PAGE % ('<section id="ch01-a" class="level3">\n<h3>Section a</h3>\n<p>Back to <a href="ch001.xhtml#ch01">one</a>.</p>\n'
                  '<section id="ch01-a-deep" class="level4 unnumbered">\n<h4 class="unnumbered">Deep</h4>\n<p>x</p>\n</section>\n</section>')


def navigation(*hrefs: str) -> str:
    items = "".join(f'<li><a href="{h}">entry</a></li>' for h in hrefs)
    return PAGE % f'<nav epub:type="toc" id="toc"><ol>{items}</ol></nav><nav epub:type="landmarks" hidden="hidden"><ol><li><a href="#toc">t</a></li></ol></nav>'


def ncx(*srcs: str) -> str:
    return "<ncx><navMap>" + "".join(f'<navPoint><content src="{s}" /></navPoint>' for s in srcs) + "</navMap></ncx>"


def write_epub(path: pathlib.Path, nav_doc: str, ncx_doc: str) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, text in (("EPUB/nav.xhtml", nav_doc), ("EPUB/toc.ncx", ncx_doc), ("EPUB/text/ch001.xhtml", CHAPTER),
                           ("EPUB/text/ch002.xhtml", SECTION), ("EPUB/media/f.svg", "<svg/>")):
            z.writestr(name, text, compress_type=zipfile.ZIP_DEFLATED)


def test_the_id_of_a_section_moves_to_its_heading():
    text, moved = nav.ids_to_headings(SECTION)
    assert moved == 2
    assert '<section class="level3">\n<h3 id="ch01-a">Section a</h3>' in text
    assert '<section class="level4 unnumbered">\n<h4 id="ch01-a-deep" class="unnumbered">Deep</h4>' in text
    assert "<section id=" not in text
    assert nav.ids_to_headings(text) == (text, 0)              # a second run changes nothing


def test_a_section_without_a_heading_and_a_heading_with_an_id_keep_what_they_have():
    notes = '<section id="footnotes" class="footnotes">\n<hr />\n<ol><li>n</li></ol>\n</section>'
    assert nav.ids_to_headings(notes) == (notes, 0)
    own = '<section id="outer" class="level2">\n<h2 class="x" id="inner">T</h2>\n</section>'
    assert nav.ids_to_headings(own) == (own, 0)


def test_the_first_heading_of_a_document_is_known_only_after_the_move():
    assert nav.first_heading_id(SECTION) is None
    assert nav.first_heading_id(nav.ids_to_headings(SECTION)[0]) == "ch01-a"
    title_page = PAGE % '<section epub:type="titlepage" class="titlepage">\n<h1 class="title">T</h1>\n</section>'
    assert nav.first_heading_id(nav.ids_to_headings(title_page)[0]) is None


def test_a_link_to_the_start_of_a_file_loses_its_fragment_and_no_other_link_changes():
    starts = {"EPUB/text/ch001.xhtml": "ch01", "EPUB/text/ch002.xhtml": "ch01-a"}
    text, changed = nav.plain_starts(CHAPTER, "EPUB/text/ch001.xhtml", starts)
    assert changed == 1
    assert '<a href="ch002.xhtml">a</a>' in text                       # the first heading of the other file
    assert '<a href="ch002.xhtml#ch01-a-deep">deep</a>' in text         # a place inside it
    assert '<a href="#ch01">here</a>' in text                           # a link inside one file
    assert '<a href="https://example.org/x#y">the web</a>' in text
    text, changed = nav.plain_starts(navigation("text/ch002.xhtml#ch01-a", "text/ch002.xhtml#ch01-a-deep"), "EPUB/nav.xhtml", starts)
    assert changed == 1 and 'href="text/ch002.xhtml"' in text and 'href="text/ch002.xhtml#ch01-a-deep"' in text
    text, changed = nav.plain_starts(ncx("text/ch001.xhtml#ch01"), "EPUB/toc.ncx", starts)
    assert changed == 1 and 'src="text/ch001.xhtml"' in text


def test_rewrite_keeps_the_archive_and_check_finds_no_problem(tmp_path):
    book = tmp_path / "book.epub"
    write_epub(book, navigation("text/ch001.xhtml", "text/ch002.xhtml#ch01-a"), ncx("text/ch001.xhtml", "text/ch002.xhtml#ch01-a"))
    stats, problems = nav.check(book)
    assert len(problems) == 4                   # two documents with section ids, one nav entry and one NCX entry
    assert nav.rewrite(book) == {"documents": 3, "ids_moved": 3, "links_plain": 4, "also": []}
    with zipfile.ZipFile(book) as z:
        infos = z.infolist()
        assert infos[0].filename == "mimetype" and infos[0].compress_type == zipfile.ZIP_STORED
        assert [i.filename for i in infos][1:] == ["EPUB/nav.xhtml", "EPUB/toc.ncx", "EPUB/text/ch001.xhtml", "EPUB/text/ch002.xhtml", "EPUB/media/f.svg"]
        assert z.read("EPUB/media/f.svg") == b"<svg/>"
        assert z.testzip() is None
        assert '<a href="ch001.xhtml">one</a>' in z.read("EPUB/text/ch002.xhtml").decode()
    stats, problems = nav.check(book)
    assert problems == []
    assert stats["nav_entries"] == 2 and stats["ncx_entries"] == 2 and stats["fragment_links"] == 3
    assert nav.rewrite(book) == {"documents": 3, "ids_moved": 0, "links_plain": 0, "also": []}


def test_rewrite_applies_more_changes_to_every_document_in_the_same_pass(tmp_path):
    book = tmp_path / "book.epub"
    write_epub(book, navigation("text/ch001.xhtml"), ncx("text/ch001.xhtml"))
    stats = nav.rewrite(book, also=[lambda text: (text.replace("<p>", '<p class="x">'), text.count("<p>")),
                                    lambda text: (text, 0)])
    assert stats == {"documents": 3, "ids_moved": 3, "links_plain": 2, "also": [3, 0]}
    with zipfile.ZipFile(book) as z:
        assert z.infolist()[0].filename == "mimetype" and z.testzip() is None
        assert '<p class="x">See <a href="ch002.xhtml">a</a>' in z.read("EPUB/text/ch001.xhtml").decode()    # both changes
        assert z.read("EPUB/toc.ncx").decode() == ncx("text/ch001.xhtml")       # only the XHTML documents
    assert nav.check(book)[1] == []


def test_check_reports_an_entry_inside_a_file_and_an_entry_without_a_file(tmp_path):
    book = tmp_path / "book.epub"
    write_epub(book, navigation("text/ch001.xhtml", "text/ch002.xhtml#ch01-a-deep", "text/ch009.xhtml"), ncx("text/ch001.xhtml"))
    nav.rewrite(book)
    _, problems = nav.check(book)
    assert len(problems) == 2
    assert "does not open the start of a file" in problems[0] and "ch01-a-deep" in problems[0]
    assert "names no file of the book" in problems[1] and "ch009" in problems[1]


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc (the book builder's own prerequisite)")
def test_with_pandoc_every_contents_entry_opens_the_start_of_a_file(tmp_path):
    md = ("# Contents {#contents}\n\n- [One](#ch01)\n- [B](#ch01-b)\n\n# Part I {#part-1}\n\n## One {#ch01}\n\nText, see [deep](#ch01-b-deep).\n\n"
          "### A {#ch01-a}\n\na\n\n### B {#ch01-b}\n\nb\n\n#### Deep {#ch01-b-deep}\n\nd\n")
    book = tmp_path / "book.epub"
    subprocess.run(["pandoc", "--from", "gfm+attributes", "--to", "epub3", "--toc-depth=3", "--split-level=3", "--metadata", "title=T",
                    "-o", str(book)], input=md, text=True, check=True, cwd=tmp_path)
    moved = nav.rewrite(book)
    stats, problems = nav.check(book)
    assert problems == []
    assert stats["nav_entries"] == 5 and moved["ids_moved"] == 6 and moved["links_plain"] == 2
    assert stats["fragment_links"] == 1                         # the link to the level-4 heading
    with zipfile.ZipFile(book) as z:
        opf = z.read("EPUB/content.opf").decode()
        assert not re.search(r'<itemref idref="nav"', opf)      # without --toc, the navigation document is no page
        docs = {n: z.read(n).decode() for n in z.namelist() if n.startswith("EPUB/text/ch")}
    target = [n for n, t in docs.items() if 'id="ch01-b-deep"' in t]
    assert len(target) == 1 and re.search(r'<h4 id="ch01-b-deep">', docs[target[0]])
    linked = re.search(r'href="(ch\d+\.xhtml)#ch01-b-deep"', "".join(docs.values()))
    assert linked and "EPUB/text/" + linked.group(1) == target[0]
