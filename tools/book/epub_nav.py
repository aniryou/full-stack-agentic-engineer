#!/usr/bin/env python3
"""epub_nav.py: the links of the finished EPUB, in the form that a reader application follows most reliably.

pandoc writes a section as ``<section id="x"><h3>...</h3> ... </section>`` and a link to it as ``file.xhtml#x``.
That is valid, and EPUBCheck passes it. A reader application has more work with it than it looks: the element that
carries the id is a wrapper that runs over many pages, and to open a place in the middle of a long file the
application has to lay the whole file out first (formulas and figures included) before it knows the page. On
2026-12-30 the contents links of this book were reported not to work in Apple Books, although every one of them
resolved; nobody could test in the application itself, so the build now avoids both things.

``build_book.py`` splits the book at the level of its contents entries (``--split-level`` equals ``--toc-depth``),
so every entry of the contents is the start of a small file. This module does the rest, on the EPUB that pandoc
wrote:

1. ``ids_to_headings``: the id of a section moves to its heading (``<section><h3 id="x">``), so the target of a
   link is one line of text and not a wrapper;
2. ``plain_starts``: a link to the first heading of a file loses its fragment (``file.xhtml#x`` becomes
   ``file.xhtml``), because the start of a file needs no search.

``check`` then states what holds: every entry of the navigation document and of the NCX is a file of the book
without a fragment, and no section still carries the id of its heading.

    python3 tools/book/epub_nav.py book.epub            # print what check() finds
    python3 tools/book/epub_nav.py --rewrite book.epub  # move the ids and shorten the links first

Standard library only. ``tools/ci/tests/test_book_nav.py`` holds the rules.
"""
from __future__ import annotations

import os
import posixpath
import re
import sys
import zipfile

# pandoc's section, the heading that follows it and (after the move) the first heading of a document
SECTION = re.compile(r'<section id="([^"]*)"((?:\s[^>]*)?)>(\s*)<(h[1-6])(?![^>]*\sid=)(?=[\s>])')
FIRST_HEADING = re.compile(r'<body[^>]*>\s*<section[^>]*>\s*<h[1-6] id="([^"]+)"')
LINK = re.compile(r'\b(href|src)="([^"#]*)#([^"]*)"')
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
TOC_NAV = re.compile(r'<nav\b[^>]*epub:type="toc"[^>]*>(.*?)</nav>', re.S)
NAV_HREF = re.compile(r'<a\b[^>]*\bhref="([^"]*)"')
NCX_SRC = re.compile(r'<content\b[^>]*\bsrc="([^"]*)"')


def ids_to_headings(xhtml: str) -> tuple[str, int]:
    """(document, how many moved): the id of every section that starts with a heading, on that heading."""
    return SECTION.subn(lambda m: f'<section{m.group(2)}>{m.group(3)}<{m.group(4)} id="{m.group(1)}"', xhtml)


def first_heading_id(xhtml: str) -> str | None:
    """The id of the heading that a document starts with, when ids_to_headings has run; else None."""
    m = FIRST_HEADING.search(xhtml)
    return m.group(1) if m else None


def _target(name: str, file: str) -> str:
    """The archive name that `file`, written in the document `name`, points to."""
    return posixpath.normpath(posixpath.join(posixpath.dirname(name), file))


def plain_starts(text: str, name: str, starts: dict[str, str]) -> tuple[str, int]:
    """(document, how many changed): links to the first heading of another file, without their fragment.

    `starts` maps the archive name of a document to the id of the heading it starts with. A link inside one file
    (``#x``) and a link with a scheme stay as they are.
    """
    changed = 0

    def fix(m: re.Match) -> str:
        nonlocal changed
        attr, file, frag = m.groups()
        if not file or SCHEME.match(file) or starts.get(_target(name, file)) != frag:
            return m.group(0)
        changed += 1
        return f'{attr}="{file}"'

    return LINK.sub(fix, text), changed


def rewrite(path: str | os.PathLike, also=()) -> dict:
    """Move the ids and shorten the links of the EPUB at `path`, in place. Returns the counts.

    `also` holds more changes for the same pass over the archive: each is a function that takes the text of one
    XHTML document and returns (text, how many changes). Their totals are the list under "also" in the counts.
    """
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        data = {i.filename: z.read(i.filename) for i in infos}
    docs = [n for n in data if n.endswith(".xhtml")]
    texts: dict[str, str] = {}
    starts: dict[str, str] = {}
    stats = {"documents": len(docs), "ids_moved": 0, "links_plain": 0, "also": [0] * len(also)}
    for n in docs:
        texts[n], moved = ids_to_headings(data[n].decode("utf-8"))
        stats["ids_moved"] += moved
        for k, change in enumerate(also):
            texts[n], changed = change(texts[n])
            stats["also"][k] += changed
        first = first_heading_id(texts[n])
        if first:
            starts[n] = first
    for n in [n for n in data if n.endswith(".ncx")]:
        texts[n] = data[n].decode("utf-8")
    for n in texts:
        texts[n], changed = plain_starts(texts[n], n, starts)
        stats["links_plain"] += changed
    tmp = str(path) + ".tmp"
    with zipfile.ZipFile(tmp, "w") as z:      # the same entries in the same order: mimetype first and stored
        for i in infos:
            body = texts[i.filename].encode("utf-8") if i.filename in texts else data[i.filename]
            z.writestr(i, body, compress_type=i.compress_type)
    os.replace(tmp, path)
    return stats


def check(path: str | os.PathLike) -> tuple[dict[str, int], list[str]]:
    """(counts, problems) for the EPUB at `path`. No problem means: every entry of the contents opens the start
    of a file of the book, and no section carries the id of its heading."""
    problems: list[str] = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        docs = sorted(n for n in names if n.endswith(".xhtml"))
        texts = {n: z.read(n).decode("utf-8") for n in docs + sorted(n for n in names if n.endswith(".ncx"))}
    stats = {"documents": len(docs), "nav_entries": 0, "ncx_entries": 0, "fragment_links": 0, "largest_kb": 0}
    for n in docs:
        stats["largest_kb"] = max(stats["largest_kb"], len(texts[n].encode("utf-8")) // 1000)
        left = SECTION.findall(texts[n])
        if left:
            problems.append(f"{n}: {len(left)} sections still carry the id of their heading (first: {left[0][0]})")
        stats["fragment_links"] += sum(1 for _, file, _ in LINK.findall(texts[n]) if not SCHEME.match(file))
    navs = [n for n in docs if TOC_NAV.search(texts[n])]
    if len(navs) != 1:
        problems.append(f"expected one navigation document with a toc nav, found {len(navs)}")
    for n in navs:
        for href in NAV_HREF.findall(TOC_NAV.search(texts[n]).group(1)):
            stats["nav_entries"] += 1
            if "#" in href:
                problems.append(f"{n}: the entry {href} does not open the start of a file")
            elif _target(n, href) not in names:
                problems.append(f"{n}: the entry {href} names no file of the book")
    for n in [n for n in texts if n.endswith(".ncx")]:
        for src in NCX_SRC.findall(texts[n]):
            stats["ncx_entries"] += 1
            if "#" in src:
                problems.append(f"{n}: the entry {src} does not open the start of a file")
            elif _target(n, src) not in names:
                problems.append(f"{n}: the entry {src} names no file of the book")
    return stats, problems


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--rewrite"]
    if len(args) != 1:
        raise SystemExit("usage: epub_nav.py [--rewrite] book.epub")
    if "--rewrite" in sys.argv[1:]:
        print("rewrite:", rewrite(args[0]))
    stats, problems = check(args[0])
    print("check:", stats)
    for p in problems[:20]:
        print("  ", p)
    if problems:
        raise SystemExit(f"{len(problems)} problems")


if __name__ == "__main__":
    main()
