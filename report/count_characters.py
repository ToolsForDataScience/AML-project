"""Count the characters of a LaTeX report's body text, including spaces.

Not counted: comments, everything before \\maketitle, figures, tables, the
bibliography, and LaTeX commands themselves. The text inside formatting commands
such as \\emph{...} and section titles is counted. Inline math counts as written.
This is an approximation; check the course's own rule for what it includes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

LIMIT = 11_000
DROPPED_ENVIRONMENTS = ("figure", "figure*", "table", "table*", "thebibliography")
DROPPED_COMMANDS = ("cite", "ref", "eqref", "label", "includegraphics", "bibliography", "bibliographystyle")


def body_text(source: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", source)
    if r"\maketitle" in text:
        text = text.split(r"\maketitle", 1)[1]
    text = text.split(r"\end{document}", 1)[0]
    for environment in DROPPED_ENVIRONMENTS:
        name = re.escape(environment)
        text = re.sub(rf"\\begin\{{{name}\}}.*?\\end\{{{name}\}}", "", text, flags=re.S)
    text = re.sub(rf"\\(?:{'|'.join(DROPPED_COMMANDS)})\*?(\[[^\]]*\])?\{{[^}}]*\}}", "", text)
    text = re.sub(r"\\(?:begin|end)\{[^}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", text)  # keep the {argument} text, drop the command
    text = re.sub(r"\\(.)", r"\1", text)  # escaped characters such as \% count once
    text = text.replace("{", "").replace("}", "").replace("~", " ")
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tex", type=Path, nargs="?", default=Path(__file__).with_name("main.tex"))
    args = parser.parse_args()
    count = len(body_text(args.tex.read_text(encoding="utf-8")))
    print(f"{count:,} of {LIMIT:,} characters ({count / LIMIT:.0%}); {LIMIT - count:,} left")


if __name__ == "__main__":
    main()
