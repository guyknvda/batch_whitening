"""Self-contained HTML of ns_chol_invention_disclosure.md, for printing to PDF from a browser:
    /usr/bin/python3 nlp/docs/make_disclosure_html.py
Writes nlp/docs/ns_chol_invention_disclosure.html with the figures embedded. Math is typeset by MathJax,
so the page needs internet access when opened. Handles only the Markdown used in the disclosure.
"""
import base64
import html
import os
import re

DOCS = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DOCS, "ns_chol_invention_disclosure.md")
OUT = os.path.join(DOCS, "ns_chol_invention_disclosure.html")

HEAD = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<script>
MathJax = {{tex: {{inlineMath: [['$', '$']], displayMath: [['$$', '$$']]}}, svg: {{fontCache: 'global'}}}};
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>
body {{ font-family: Georgia, "Times New Roman", serif; font-size: 11pt; line-height: 1.45; color: #111;
        max-width: 50em; margin: 2em auto; padding: 0 1em; }}
h1 {{ font-size: 17pt; line-height: 1.25; }}
h2 {{ font-size: 14pt; margin-top: 1.6em; border-bottom: 1px solid #ccc; padding-bottom: 0.15em; }}
h3 {{ font-size: 12pt; margin-top: 1.3em; }}
table {{ border-collapse: collapse; margin: 0.8em 0; font-size: 9.5pt; }}
th, td {{ border: 1px solid #bbb; padding: 0.3em 0.5em; vertical-align: top; text-align: left; }}
th {{ background: #f2f2f2; }}
img {{ max-width: 100%; display: block; margin: 1em auto 0.3em; }}
code {{ font-size: 9.5pt; background: #f4f4f4; padding: 0 0.2em; }}
hr {{ border: 0; border-top: 1px solid #ccc; margin: 1.5em 0; }}
p.caption {{ margin-top: 0.2em; font-size: 10pt; }}
@media print {{
  body {{ margin: 0; max-width: none; }}
  img, table, p.caption {{ page-break-inside: avoid; }}
  h2, h3 {{ page-break-after: avoid; }}
}}
</style></head><body>
"""


def embed(path):
    with open(os.path.join(DOCS, path), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def inline(text):
    math = []

    def keep(m):
        math.append(html.escape(m[0], quote=False))
        return f"\x00{len(math) - 1}\x00"

    text = re.sub(r"\$\$.+?\$\$|\$[^$]+?\$", keep, text)
    text = re.sub(r"`([^`]+)`", lambda m: "<code>" + html.escape(m[1]) + "</code>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return re.sub("\x00(\\d+)\x00", lambda m: math[int(m[1])], text)


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert(md):
    lines = md.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif m := re.match(r"(#{1,3}) (.*)", line):
            n = len(m[1])
            out.append(f"<h{n}>{inline(m[2])}</h{n}>")
            i += 1
        elif line.strip() == "---":
            out.append("<hr>")
            i += 1
        elif m := re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line):
            out.append(f'<img alt="{m[1]}" src="{embed(m[2])}">')
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells(rows[0])) + "</tr>")
            for r in rows[2:]:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells(r)) + "</tr>")
            out.append("</table>")
        elif re.match(r"(- |\d+\. )", line):
            tag = "ul" if line.startswith("- ") else "ol"
            items = []
            while i < len(lines) and re.match(r"(- |\d+\. )", lines[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i]))
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t)}</li>" for t in items) + f"</{tag}>")
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(r"(#{1,3} |\||- |\d+\. |!\[|---$)", lines[i]):
                para.append(inline(lines[i].rstrip()) + ("<br>" if lines[i].endswith("  ") else ""))
                i += 1
            cls = ' class="caption"' if para[0].startswith("<span") else ""
            out.append(f"<p{cls}>" + "\n".join(para) + "</p>")
    return "\n".join(out)


def main():
    md = open(SRC).read()
    title = re.match(r"# (.*)", md)[1]
    with open(OUT, "w") as f:
        f.write(HEAD.format(title=html.escape(title)) + convert(md) + "\n</body></html>\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
