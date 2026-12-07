"""Render the Chinese experiment reports with WeasyPrint or the main report with XeLaTeX."""

import argparse
from pathlib import Path
from subprocess import check_output
from urllib.parse import urlparse

repo = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--project", action="store_true", help="render the consolidated project report")
mode.add_argument("--supplement", action="store_true", help="render the sample-budget supplement")
parser.add_argument("--output", type=Path, help="override the destination PDF path")
args = parser.parse_args()
if args.project:
    from render_project_report import render

    render(repo / "docs/project-report.md", args.output or repo / "paper/project-report-zh.pdf")
    raise SystemExit(0)

from lxml import html
from weasyprint import HTML

if args.supplement:
    markdown = repo / "docs/sampling-supplement/README.md"
    filename = "sampling-supplement-zh.pdf"
else:
    markdown = repo / "docs/active-inference/README.md"
    filename = "active-inference-zh.pdf"
source = markdown.parent
output = args.output or repo / "paper" / filename
markup = check_output(
    [
        "pandoc",
        "-f",
        "gfm",
        "-t",
        "html5",
        "--wrap=none",
        "--no-highlight",
        str(markdown),
    ],
    text=True,
)
page = html.fragment_fromstring(markup, create_parent="main")
for link in page.xpath(".//a[@href]"):
    href = link.get("href")
    if urlparse(href).scheme:
        continue
    path = (source / href).resolve()
    if path != output and not path.exists():
        raise FileNotFoundError(path)
    kind = "tree" if path.is_dir() else "blob"
    link.set(
        "href",
        f"https://github.com/junyii37/diffusion-26-fall/{kind}/main/{path.relative_to(repo)}",
    )
for picture in page.xpath(".//img"):
    path = (source / picture.get("src")).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    picture.set("src", path.as_uri())
    if args.supplement:
        wrapper = picture.getparent()
        wrapper.tag = "figure"
        caption = html.Element("figcaption")
        caption.text = picture.get("alt")
        wrapper.append(caption)
headings = page.xpath(".//h2")
if args.supplement:
    new_pages = [h for h in headings if h.text_content().startswith(("2　", "3　", "4　"))]
else:
    for caption in page.xpath(".//figcaption"):
        caption.drop_tree()
    section_titles = (
        "固定总时间",
        "面积精度",
        "原任务",
        "扩散教师贡献",
        "真实细胞换成短脉冲",
    )
    new_pages = [h for h in headings if h.text_content().startswith(section_titles)]
for heading in new_pages:
    heading.set("class", "new-page")
css = """
@page {size:A4;margin:16mm 18mm;@bottom-right {content:counter(page);font:9pt 'Noto Sans CJK SC';color:#52616a}}
body {font:10.3pt/1.60 'Noto Serif CJK SC',serif;color:#19282f;margin:0}
h1,h2,strong,th{font-family:'Noto Sans CJK SC',sans-serif}
h1{font-size:20pt;line-height:1.3;margin:0 0 4mm}h2{font-size:14pt;margin:5mm 0 2mm;break-after:avoid}
h1+p{font-size:11pt}p{margin:2.1mm 0;orphans:2;widows:2}
figure{margin:3mm 0}img{width:100%;display:block}a{color:#19647b;text-decoration:none}
table{width:100%;border-collapse:collapse;margin:3mm 0;border-top:1pt solid #455964;border-bottom:.7pt solid #758792}
td,th{font:9.2pt/1.5 'Noto Sans CJK SC',sans-serif;padding:1.4mm 1.5mm;text-align:left}
th{font-weight:600;border-bottom:.6pt solid #829099}tbody tr+tr td{border-top:.3pt solid #d2d9dc}
tr{break-inside:avoid}pre{white-space:pre-wrap;background:#f3f5f6;padding:2mm}code{font:8.3pt 'DejaVu Sans Mono','Noto Sans Mono CJK SC',monospace}
.new-page{break-before:page;margin-top:0}
"""
if args.supplement:
    css += """
@page { margin:19mm 19mm 16mm;
  @top-left {content:'扩散模型课程项目  /  A2';font:8pt 'Noto Sans CJK SC';color:#3e5a5c}
  @top-right {content:'项目总报告';font:8pt 'Noto Sans CJK SC';color:#3e5a5c} }
@page:first { @top-left {content:none} @top-right {content:none} }
h1 {font-size:23pt;line-height:1.35;color:#152c30;margin-bottom:2mm}
h1+p {font:10pt 'Noto Sans CJK SC';color:#3e6667;margin-bottom:7mm}
h1+p em {font-style:normal}
body {font-size:10.6pt;line-height:1.66}
h2 {font-size:15pt;color:#18363b;margin-bottom:3mm}
h3 {font:600 11pt/1.45 'Noto Sans CJK SC',sans-serif;color:#18363b;margin:3mm 0 1.5mm;break-after:avoid}
p {margin:2.8mm 0}
li {margin:1.8mm 0} ol,ul {padding-left:1.5em}
figure {break-inside:avoid;margin:4mm 0}
figcaption {font:8.4pt/1.45 'Noto Sans CJK SC';color:#495d62;margin-top:1.2mm}
th {background:#edf3f2}
table {margin:1.6mm 0 3.5mm;break-inside:avoid}
p:has(+ table) {break-after:avoid;margin-bottom:0}
h2.new-page ~ p, h2.new-page ~ ul, h2.new-page ~ ol {font-size:9.6pt;line-height:1.5}
h2.new-page ~ ul li, h2.new-page ~ ol li {margin:1.35mm 0;break-inside:avoid}
"""
if args.supplement:
    css += """@page { @top-right {content:'补充实验报告'} }
    h2.new-page ~ p {font-size:10.6pt;line-height:1.62}
    """
title = page.find("h1").text_content()
document = (
    f'<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>'
    + "<style>"
    + css
    + "</style><body>"
    + html.tostring(page, encoding="unicode", method="html")
    + "</body></html>"
)
HTML(string=document, base_url=source.as_uri() + "/").write_pdf(output)
