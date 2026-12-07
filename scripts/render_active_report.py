"""Build the Chinese PDF from the published experiment note (pandoc, lxml and WeasyPrint)."""

from pathlib import Path
from subprocess import check_output
from urllib.parse import urlparse

from lxml import html
from weasyprint import HTML

repo = Path(__file__).resolve().parents[1]
source = repo / "docs/active-inference"
output = repo / "paper/active-inference-zh.pdf"
markup = check_output(
    [
        "pandoc",
        "-f",
        "gfm",
        "-t",
        "html5",
        "--wrap=none",
        "--no-highlight",
        str(source / "README.md"),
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
    picture.set("src", (source / picture.get("src")).resolve().as_uri())
for caption in page.xpath(".//figcaption"):
    caption.drop_tree()
for h in page.xpath(".//h2"):
    if h.text_content().startswith(("固定总时间", "面积精度", "原任务", "扩散教师贡献", "真实细胞换成短脉冲")):
        h.set("class", "new-page")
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
document = (
    '<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>三针电压能判断什么，还能预测什么？</title>'
    + "<style>"
    + css
    + "</style><body>"
    + html.tostring(page, encoding="unicode", method="html")
    + "</body></html>"
)
HTML(string=document, base_url=source.as_uri() + "/").write_pdf(output)
