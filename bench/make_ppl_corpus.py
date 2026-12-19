"""Plain-text evaluation corpus from the Rust book shipped with rustup (no download).

The chapters are read in order, the HTML of each page's <main> is reduced to text
(paragraphs and code blocks separated by blank lines), and written to
bench/data/rust_book.txt.  Used by `fpt-llm ppl` to compare numeric formats; the
absolute perplexity is not comparable with published wikitext numbers.
"""
import glob
import html.parser
import os
import re
import sys


class Text(html.parser.HTMLParser):
    BLOCK = {"p", "pre", "h1", "h2", "h3", "h4", "li", "tr", "blockquote", "div"}

    def __init__(self):
        super().__init__()
        self.depth_main = 0
        self.skip = 0
        self.out = []

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.depth_main += 1
        if tag in ("script", "style", "nav", "button"):
            self.skip += 1
        if self.depth_main and tag in self.BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag):
        if tag == "main":
            self.depth_main -= 1
        if tag in ("script", "style", "nav", "button") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if self.depth_main and not self.skip:
            self.out.append(data)


def page_text(path):
    p = Text()
    p.feed(open(path, encoding="utf-8").read())
    t = "".join(p.out)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def main():
    root = os.path.expanduser("~/.rustup/toolchains")
    pages = glob.glob(os.path.join(root, "*", "share/doc/rust/html/book/ch*.html"))
    if not pages:
        sys.exit("Rust book not found under ~/.rustup")
    key = lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p))]
    pages = sorted(set(pages), key=key)
    seen, parts = set(), []
    for p in pages:
        b = os.path.basename(p)
        if b in seen:
            continue
        seen.add(b)
        parts.append(page_text(p))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rust_book.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    text = "\n\n".join(parts) + "\n"
    open(out, "w", encoding="utf-8").write(text)
    print(f"{len(seen)} pages, {len(text)} characters -> {out}")


if __name__ == "__main__":
    main()
