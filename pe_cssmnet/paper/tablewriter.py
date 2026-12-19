"""
Write one table in three formats: CSV (data), LaTeX booktabs (.tex) and Word (.docx).

A table = caption + header (list of column titles; a title may hold a second line after '\n')
+ rows. Every row is a list of cells; a cell is either a string or a dict
{"t": text, "b": bold, "u": underline}. Row options via a dict entry at the end: {"_shade": True}
(proposed model, light orange), {"_rule": True} (horizontal rule above the row, between groups).
The first column may be merged vertically: put the text in the first row of a group and "" below.
"""
import csv
import os

import common as c

SHADE = "FBE9DF"


def _cell(x):
    return x if isinstance(x, dict) else {"t": str(x)}


def _split(rows):
    out = []
    for r in rows:
        opts = r[-1] if r and isinstance(r[-1], dict) and any(k.startswith("_") for k in r[-1]) else {}
        cells = [_cell(x) for x in (r[:-1] if opts else r)]
        out.append((cells, opts))
    return out


def _tex_escape(s):
    rep = {"%": "\\%", "&": "\\&", "#": "\\#", "_": "\\_", "±": "$\\pm$", "≥": "$\\geq$", "≤": "$\\leq$",
           "κ": "$\\kappa$", "Δ": "$\\Delta$", "°": "$^\\circ$", "×": "$\\times$", "†": "$^\\dagger$",
           "→": "$\\rightarrow$", "<": "$<$", ">": "$>$", "−": "$-$", "‡": "$^\\ddagger$"}
    return "".join(rep.get(ch, ch) for ch in s)


def print_table(caption, header, rows, notes=""):
    """Plain-text version of the table in the terminal."""
    head = [h.replace("\n", " ") for h in header]
    body = [[x["t"] + (" *" if x.get("b") else "") for x in cells] for cells, _ in rows]
    w = [max(len(r[j]) for r in [head] + body) for j in range(len(head))]
    line = "-+-".join("-" * x for x in w)
    print("\n" + caption)
    print(" | ".join(h.ljust(w[j]) for j, h in enumerate(head)))
    print(line)
    for (cells, o), r in zip(rows, body):
        if o.get("_rule"):
            print(line)
        print(" | ".join(v.ljust(w[j]) for j, v in enumerate(r)))
    print("(* = best)" + ("   " + notes if notes else "") + "\n")


def write(name, caption, header, rows, notes="", label=None, wide=True, col_align=None):
    rows = _split(rows)
    ncol = len(header)
    if c.SHOW:
        print_table(caption, header, rows)
    from table_image import render
    render(name, caption, header, rows, notes)            # PNG + PDF image of the table
    # ---- CSV ----
    with open(os.path.join(c.OUT, name + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([h.replace("\n", " ") for h in header])
        for cells, _ in rows:
            w.writerow([x["t"] for x in cells])
    # ---- LaTeX ----
    align = col_align or ("l" + "c" * (ncol - 1))
    env = "table*" if wide else "table"
    L = [f"\\begin{{{env}}}[!t]", "\\centering",
         f"\\caption{{{_tex_escape(caption)}}}", f"\\label{{{label or 'tab:' + name}}}",
         "\\scriptsize", "\\setlength{\\tabcolsep}{3.5pt}", f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    two = any("\n" in h for h in header)
    L.append(" & ".join(_tex_escape(h.split("\n")[0]) for h in header) + " \\\\")
    if two:
        L.append(" & ".join(_tex_escape(h.split("\n")[1]) if "\n" in h else "" for h in header) + " \\\\")
    L.append("\\midrule")
    for cells, o in rows:
        if o.get("_rule"):
            L.append("\\midrule")
        tx = []
        for x in cells:
            s = _tex_escape(x["t"])
            if x.get("b"):
                s = f"\\textbf{{{s}}}"
            if x.get("u"):
                s = f"\\underline{{{s}}}"
            tx.append(s)
        pre = "\\rowcolor[HTML]{" + SHADE + "} " if o.get("_shade") else ""
        L.append(pre + " & ".join(tx) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        L.append("\\par\\smallskip\\parbox{\\linewidth}{\\scriptsize " + _tex_escape(notes) + "}")
    L.append(f"\\end{{{env}}}")
    with open(os.path.join(c.OUT, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("% needs \\usepackage{booktabs} and \\usepackage[table]{xcolor}\n" + "\n".join(L) + "\n")
    # ---- Word ----
    try:
        from docx import Document
        from docx.enum.section import WD_ORIENT
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Pt, Inches
    except ImportError:
        print("  python-docx not installed -> .docx skipped (python -m pip install python-docx)")
        return
    doc = Document()
    sec = doc.sections[0]
    if wide:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.6))
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.font.size = Pt(8)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.add_run(caption).font.size = Pt(8)
    t = doc.add_table(rows=1 + len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER

    def border(cell, **edges):
        tcPr = cell._tc.get_or_add_tcPr()
        b = tcPr.find(qn("w:tcBorders"))
        if b is None:
            b = OxmlElement("w:tcBorders")
            tcPr.append(b)
        for edge, sz in edges.items():
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), "000000")
            b.append(e)

    def shade(cell):
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear")
        sh.set(qn("w:color"), "auto")
        sh.set(qn("w:fill"), SHADE)
        cell._tc.get_or_add_tcPr().append(sh)

    def put(cell, x, bold_all=False):
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        for k, line in enumerate(x["t"].split("\n")):
            if k:
                p.add_run().add_break()
            r = p.add_run(line)
            r.font.size = Pt(8)
            r.bold = bool(x.get("b")) or bold_all
            r.underline = bool(x.get("u"))

    for j, h in enumerate(header):
        put(t.rows[0].cells[j], {"t": h}, bold_all=True)
        border(t.rows[0].cells[j], top=12, bottom=6)
    for i, (cells, o) in enumerate(rows, start=1):
        for j, x in enumerate(cells):
            cell = t.rows[i].cells[j]
            put(cell, x)
            if o.get("_shade") and j > 0:
                shade(cell)
            if o.get("_rule"):
                border(cell, top=4)
            if i == len(rows):
                border(cell, bottom=12)
    # merge empty first-column cells into the group cell above
    i = 1
    while i <= len(rows):
        k = i + 1
        while k <= len(rows) and rows[k - 1][0][0]["t"] == "":
            k += 1
        if k - i > 1:
            top = t.rows[i].cells[0]
            txt = top.text
            merged = top.merge(t.rows[k - 1].cells[0])
            for p in merged.paragraphs[1:]:
                p._element.getparent().remove(p._element)
            merged.paragraphs[0].text = ""
            put(merged, {"t": txt})
        i = k
    # column widths: label columns wider, the rest share the page width
    total = (sec.page_width - sec.left_margin - sec.right_margin) / 914400      # inches
    first = [1.25, 1.15] if ncol > 4 else [1.6]
    first = first[:ncol - 1]
    rest = (total - sum(first)) / (ncol - len(first))
    widths = first + [rest] * (ncol - len(first))
    t.autofit = False
    for j, col in enumerate(t.columns):
        col.width = Inches(widths[j])
    grid = t._tbl.tblGrid
    for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[j] * 1440)))
    for row in t.rows:
        for j, cell in enumerate(row.cells):
            cell.width = Inches(widths[min(j, ncol - 1)])
    if notes:
        p = doc.add_paragraph()
        p.add_run(notes).font.size = Pt(7)
    doc.save(os.path.join(c.OUT, name + ".docx"))
    print(f"  saved {name}.csv / .tex / .docx / .png / .pdf")
