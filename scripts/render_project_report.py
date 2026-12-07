"""Build the Chinese project report with pandoc and XeLaTeX.

Requires pandoc, XeLaTeX, the standard LaTeX packages used by the template,
and Noto Serif/Sans CJK SC fonts. No model-training dependencies are loaded.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit


REPO = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/junyii37/diffusion-26-fall"


def plain_text(node):
    """Get heading/cell text without relying on a Markdown regular expression."""
    if isinstance(node, list):
        return "".join(plain_text(value) for value in node)
    if isinstance(node, dict):
        if node.get("t") == "Str":
            return node["c"]
        if node.get("t") in ("Space", "SoftBreak", "LineBreak"):
            return " "
        return plain_text(node.get("c", []))
    return ""


def prepare_document(document, source):
    """Resolve resources and retain math in the pandoc syntax tree."""
    blocks = document["blocks"]
    if blocks and blocks[0].get("t") == "Header" and blocks[0]["c"][0] == 1:
        heading = blocks.pop(0)
        document["meta"]["report-title"] = {"t": "MetaInlines", "c": heading["c"][2]}
        if (
            blocks
            and blocks[0].get("t") == "Para"
            and len(blocks[0]["c"]) == 1
            and blocks[0]["c"][0].get("t") == "Emph"
        ):
            subtitle = blocks.pop(0)["c"][0]["c"]
            document["meta"]["report-subtitle"] = {"t": "MetaInlines", "c": subtitle}

    def resource(target, image=False):
        url = urlsplit(target)
        if url.scheme or target.startswith("#"):
            return target
        path = (source / unquote(url.path)).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Report resource does not exist: {path}")
        if image:
            if not path.is_file():
                raise ValueError(f"Image is not a file: {path}")
            return str(path)
        relative = path.relative_to(REPO)
        kind = "tree" if path.is_dir() else "blob"
        absolute = f"{GITHUB}/{kind}/main/{quote(relative.as_posix(), safe='/')}"
        parsed = urlsplit(absolute)
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, url.query, url.fragment))

    def visit(node):
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            kind = node.get("t")
            if kind in ("Link", "Image"):
                node["c"][2][0] = resource(node["c"][2][0], image=kind == "Image")
            elif kind == "Header":
                node["c"][0] = max(1, node["c"][0] - 1)
            elif kind == "Table":
                columns = node["c"][2]
                count = len(columns)
                if count > 1:
                    # Reserve room for method names; numeric columns wrap their headers.
                    first = {2: 0.35, 3: 0.40, 4: 0.40, 5: 0.38}.get(count, 0.34)
                    widths = [first] + [(1 - first) / (count - 1)] * (count - 1)
                    for column, width in zip(columns, widths, strict=True):
                        column[1] = {"t": "ColWidth", "c": width}
            visit(node.get("c", []))

    visit(blocks)
    paginated = []
    appendix_started = False
    for index, block in enumerate(blocks):
        if block.get("t") == "Header":
            title = plain_text(block["c"][2])
            if title.startswith("附录"):
                command = "\\FloatBarrier\n\\Needspace{10\\baselineskip}" if appendix_started else "\\clearpage"
                paginated.append({"t": "RawBlock", "c": ["latex", command]})
                appendix_started = True
            elif title == "参考文献":
                paginated.append({"t": "RawBlock", "c": ["latex", "\\clearpage"]})
            elif block["c"][0] == 1 and title[:1].isdigit():
                paginated.append({"t": "RawBlock", "c": ["latex", "\\FloatBarrier\n\\Needspace{12\\baselineskip}"]})
            elif block["c"][0] == 2 and not appendix_started:
                paginated.append({"t": "RawBlock", "c": ["latex", "\\FloatBarrier"]})
        next_is_table = index + 1 < len(blocks) and blocks[index + 1].get("t") == "Table"
        is_caption = block.get("t") == "Para" and plain_text(block).startswith("表")
        preceding_caption = (
            index > 0 and blocks[index - 1].get("t") == "Para"
            and plain_text(blocks[index - 1]).startswith("表")
        )
        if (is_caption and next_is_table) or (block.get("t") == "Table" and not preceding_caption):
            table = blocks[index + 1] if is_caption else block
            rows = list(table["c"][3][1])
            for body in table["c"][4]:
                rows.extend(body[2])
                rows.extend(body[3])
            rows.extend(table["c"][5][1])
            if len(rows) <= 16:
                widths = [column[1]["c"] for column in table["c"][2]]

                def units(text):
                    return sum(1 if unicodedata.east_asian_width(char) in "WF" else 0.55 for char in text)

                row_lines = sum(
                    max(
                        math.ceil(units(plain_text(cell[4])) / max(5, 53 * width - 1.5))
                        for cell, width in zip(row[1], widths, strict=True)
                    )
                    for row in rows
                )
                caption_lines = math.ceil(units(plain_text(block)) / 43) if is_caption else 0
                needed = row_lines * 15 + caption_lines * 17 + 23
                paginated.append({"t": "RawBlock", "c": ["latex", f"\\Needspace{{{needed}pt}}"]})
        paginated.append(block)
    document["blocks"] = paginated
    return document


def run(command, *, cwd=None, env=None, input_text=None):
    result = subprocess.run(
        command, cwd=cwd, env=env, input=input_text, text=True, capture_output=True
    )
    if result.returncode:
        details = "\n".join((result.stdout + result.stderr).splitlines()[-45:])
        raise RuntimeError(f"Command failed: {' '.join(map(str, command))}\n{details}")
    return result.stdout


def latex_environment(build):
    """Also support minimal TeX installations with missing generated caches."""
    environment = os.environ.copy()
    package = subprocess.run(
        ["kpsewhich", "fontspec.sty"], capture_output=True, text=True, env=environment
    )
    if not package.stdout.strip():
        # Search installed package trees directly when their ls-R database is absent.
        trees = run(["kpsewhich", "-var-value=TEXMF"], env=environment).strip()
        if trees:
            environment["TEXMF"] = trees.replace("!!", "")
    fmt = subprocess.run(
        ["kpsewhich", "xelatex.fmt"], capture_output=True, text=True, env=environment
    )
    if not fmt.stdout.strip():
        run(
            [
                "xelatex", "-ini", "-etex", "-jobname=xelatex", "-progname=xelatex",
                "-interaction=nonstopmode", "-halt-on-error", "xelatex.ini",
            ],
            cwd=build,
            env=environment,
        )
        environment["TEXFORMATS"] = str(build) + os.pathsep + environment.get("TEXFORMATS", "")
    return environment


def render(markdown, output):
    markdown, output = Path(markdown).resolve(), Path(output).resolve()
    for executable in ("pandoc", "xelatex", "kpsewhich"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Install {executable} to build the project report.")
    document = json.loads(
        run([
            "pandoc", "--from=markdown+pipe_tables+tex_math_dollars+implicit_figures",
            "--to=json", str(markdown),
        ])
    )
    document = prepare_document(document, markdown.parent)
    latex = run(
        [
            "pandoc", "--from=json", "--to=latex", "--standalone", "--no-highlight",
            "--template", str(REPO / "paper/project-report-template.tex"),
        ],
        input_text=json.dumps(document, ensure_ascii=False),
    )
    with tempfile.TemporaryDirectory(prefix="diffusion-project-report-") as temporary:
        build = Path(temporary)
        (build / "report.tex").write_text(latex, encoding="utf-8")
        environment = latex_environment(build)
        for _ in range(2):
            run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                cwd=build,
                env=environment,
            )
        log = (build / "report.log").read_text(encoding="utf-8", errors="replace")
        warnings = [line for line in log.splitlines() if "Overfull" in line or "Missing character" in line]
        if warnings:
            print("Layout warnings:\n" + "\n".join(warnings))
        output.parent.mkdir(parents=True, exist_ok=True)
        # The published file is replaced only after a complete successful build.
        pending = output.with_name(output.name + ".tmp")
        shutil.copyfile(build / "report.pdf", pending)
        pending.replace(output)
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPO / "docs/project-report.md")
    parser.add_argument("--output", type=Path, default=REPO / "paper/project-report-zh.pdf")
    arguments = parser.parse_args()
    render(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
