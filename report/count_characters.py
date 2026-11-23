"""Count a LaTeX report's characters, not including white space, against the course limit.

The assignment allows 11,000 characters "not including white spaces" (12,500 for
groups of five). Two counts are printed:

- body: running text from \\maketitle to the appendix; comments, figures,
  tables, the bibliography and LaTeX commands are removed, but the text inside
  formatting commands such as \\emph{...} and section titles is kept;
- with captions and tables: the body plus figure captions and table contents,
  in case these are counted too.

The rule does not say which applies, so stay under the limit with the second
count if possible. Everything after \\appendix is excluded from both.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

LIMIT = 11_000
FLOATS = ("figure", "figure*", "table", "table*")
DROPPED_COMMANDS = ("cite", "ref", "eqref", "label", "includegraphics", "bibliography", "bibliographystyle",
                    "graphicspath", "url")


def strip_commands(text: str) -> str:
    text = re.sub(rf"\\(?:{'|'.join(DROPPED_COMMANDS)})\*?(\[[^\]]*\])?\{{[^}}]*\}}", "", text)
    text = re.sub(r"\\(?:begin|end)\{[^}]*\}(\{[^}]*\})?", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", text)  # keep the {argument} text, drop the command
    text = re.sub(r"\\(.)", r"\1", text)  # escaped characters such as \% count once
    return text.replace("{", "").replace("}", "").replace("&", " ").replace("$", "")


def main_text(source: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", source)
    if r"\maketitle" in text:
        text = text.split(r"\maketitle", 1)[1]
    text = text.split(r"\end{document}", 1)[0]
    text = re.split(r"\\appendix\b", text, maxsplit=1)[0]
    return re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", text, flags=re.S)


def counts(source: str) -> tuple[int, int]:
    text = main_text(source)
    floats = "".join(re.findall(r"\\begin\{(?:figure|table)\*?\}(.*?)\\end\{(?:figure|table)\*?\}", text, flags=re.S))
    for environment in FLOATS:
        name = re.escape(environment)
        text = re.sub(rf"\\begin\{{{name}\}}.*?\\end\{{{name}\}}", "", text, flags=re.S)
    body = len(re.sub(r"\s", "", strip_commands(text)))
    return body, body + len(re.sub(r"\s", "", strip_commands(floats)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tex", type=Path, nargs="?", default=Path(__file__).with_name("main.tex"))
    parser.add_argument("--limit", type=int, default=LIMIT, help="12500 for groups of five")
    args = parser.parse_args()
    body, total = counts(args.tex.read_text(encoding="utf-8"))
    for name, count in (("body", body), ("with captions and tables", total)):
        print(f"{name}: {count:,} of {args.limit:,} characters without white space "
              f"({count / args.limit:.0%}); {args.limit - count:,} left")


if __name__ == "__main__":
    main()
