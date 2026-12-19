"""Typeset the editable Korean manuscript as a print-ready local review PDF."""
from pathlib import Path
from markdown_it import MarkdownIt
import subprocess
import re
import html
from datetime import datetime
from shutil import which
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent
MD=MarkdownIt("commonmark",{"html":False}).enable("table")
STYLE="""
@page{size:A4;margin:0}
*{box-sizing:border-box}
body{margin:0;color:#152d41;background:#edf1f4;font-family:'Malgun Gothic',sans-serif;word-break:keep-all;overflow-wrap:anywhere}
section{background:white;width:210mm;height:296.8mm;margin:auto;padding:17mm 20mm 18mm;position:relative;break-after:page}
section:last-of-type{break-after:auto}
header,footer{display:flex;justify-content:space-between;color:#3a626d;font-size:9pt;letter-spacing:.45px}
header{padding-bottom:3mm;border-bottom:1.6pt solid #183e58;margin-bottom:10mm}
footer{position:absolute;bottom:12mm;left:20mm;right:20mm;border-top:.65pt solid #b5c9cc;padding-top:3mm}
h1,h2{font-size:19pt;line-height:1.42;letter-spacing:-.7pt;margin:0 0 8mm;color:#102f4d}
h3{font-size:12.2pt;margin:6mm 0 2mm;color:#00695f}
p,li{font-size:10.8pt;line-height:1.86;letter-spacing:-.18pt;margin:0 0 3.5mm;text-align:justify}
li{margin-bottom:1.6mm}
table{width:100%;border-collapse:collapse;margin:3mm 0 5mm;font-size:9.3pt;line-height:1.58;border-top:1.4pt solid #163e59}
th,td{text-align:left;padding:2.25mm 2mm;border-bottom:.6pt solid #d0dce2}
th{background:#eaf0f3;color:#193e57}
tbody tr:nth-child(even){background:#f6f9fa}
blockquote{margin:5mm 0;background:#eef6f5;border-left:2.4pt solid #007363;padding:3mm 4mm}
blockquote p{font-size:10.5pt;text-align:left;line-height:1.72;margin:0;color:#13494a}
img{width:100%;max-height:146mm;object-fit:contain}
#p5 img{max-height:78mm} /* Preserve caption clearance on the POMDP page */
#p5 th:first-child{width:27mm}
#p5 td{padding:1.65mm 2mm}
a{color:#055d67;text-decoration:none}
code{font:9.4pt Consolas,'Malgun Gothic',monospace;background:#f1f5f8;white-space:pre-wrap}
em{font-style:normal;font-size:9pt;color:#546b77}
.cover{padding-top:23mm}
.cover header{margin-bottom:33mm}
.cover h1{font-size:23pt;line-height:1.55;letter-spacing:-.9pt;margin-bottom:13mm}
.cover h3{font-size:14pt;margin-bottom:6mm}
.cover p{font-size:12pt;line-height:1.8;text-align:left}
.cover blockquote{margin-top:24mm}
.cover blockquote p{font-size:10.6pt}
@media screen{section{margin:14px auto;box-shadow:0 2px 8px #acb8bc}}
@media print{body{background:white;-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def build(source,title):
    chunks=source.read_text(encoding="utf8").split("\n---\n")
    parts=[]
    for i,c in enumerate(chunks,1):
        body=MD.render(c.strip())
        body=re.sub(r'src="(fig[^"]+.svg)"',lambda m:'src="data:image/svg+xml;base64,'+
                    __import__("base64").b64encode((source.parent/m[1]).read_bytes()).decode()+'"',body)
        tag="cover" if i==1 else "paper"
        parts.append(f'<section class="{tag}" id="p{i}"><header><b>TRADING SYSTEM　/　V2</b><span>{title}</span></header>{body}'
                     f'<footer><span>TradingSystem</span><span>검토용　　{i:02d}　/　{len(chunks):02d}</span></footer></section>')
    out=source.with_suffix(".html")
    out.write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style>'+''.join(parts)+'</html>',encoding="utf8")
    chrome=next((p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",r"C:\Program Files\Google\Chrome\Application\chrome.exe",which("chromium")] if p and Path(p).is_file()),None)
    if not chrome: raise RuntimeError("A browser is required for PDF rendering")
    (ROOT/"artifacts").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT/"artifacts",ignore_cleanup_errors=True) as tmp:
        subprocess.run([chrome,"--headless","--no-first-run","--no-default-browser-check","--disable-gpu",
                        "--disable-background-networking","--disable-extensions","--user-data-dir="+tmp,
                        "--no-pdf-header-footer","--print-to-pdf="+str(source.with_suffix(".pdf")),out.as_uri()],
                       check=True,timeout=70)
    print(source.name,len(chunks))


if __name__=="__main__":
    build(ROOT/"manuscript/TradingSystem_v2.md","박사학위논문 개정 연구원고　·　2026.12.15")
    if (ROOT/"Defense.md").is_file(): build(ROOT/"Defense.md","심사 대응 및 재현 지침　·　2026.12.15")
